require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_speculative'

class ContextNgramTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  History = M::ContextNgram

  def test_short_prompt_and_packed_alignment
    (0..3).each { |size| assert_nil History.new([1]*size).lookup(7) }
    # The suffix occurs one byte into the first packed word.
    prefix = (1..16).to_a
    assert_nil History.new(prefix.map { |id| id << 8 } + [0]*16 + prefix).lookup(15)
  end

  def test_matching_and_continuation_stop_at_images
    prefix = (1..16).to_a
    image = -(1 << 48)
    assert_nil History.new(prefix + [image] + [1]*8 + prefix).lookup(15)
    ids = History.new(prefix + [42]*6 + [image] + prefix).lookup(15)
    assert_equal [42]*6, ids
    split = prefix.first(8) + [image] + prefix.last(8)
    assert_nil History.new(split + [70]*15 + split).lookup(15)
  end

  def test_window_expires_matches_even_after_compaction
    prefix = (1..16).to_a
    history = History.new(prefix + [42]*(History::WINDOW-prefix.size))
    (History::WINDOW-prefix.size).times { history.push(0) }
    prefix.each { |id| history.push(id) }
    assert_nil history.lookup(15)
    (100..115).each { |id| history.push(id) }
    prefix.each { |id| history.push(id) }
    assert_equal (100..106).to_a, history.lookup(7)
  end

  def test_distance_threshold_and_row_limit
    prefix = (1..8).to_a
    near = prefix + [42]*(2047-prefix.size) + prefix
    assert_nil History.new(near).lookup(7)
    far = prefix + [42]*(2048-prefix.size) + prefix
    [7,15].each do |limit|
      ids = History.new(far).lookup(limit)
      assert_equal [42]*limit, ids
    end
  end

  def test_longest_match_then_most_recent
    prefix = (1..20).to_a
    text = prefix + [41]*15 + prefix + [42]*15 + prefix.last(16) + [43]*15
    assert_equal [42]*15, History.new(text+prefix).lookup(15)
  end

  def test_tracking_resumes_after_edit_and_stops_after_miss
    prefix = (1..16).to_a
    h = History.new(prefix + (100..160).to_a + prefix)
    assert_equal (100..114).to_a, h.lookup(15)
    h.track(4)
    [100,101,102,103,999,105,106,107].each { |id| h.push(id) }
    assert_equal (108..114).to_a, h.lookup(7)
    h.track(0)
    [888,109,110,111].each { |id| h.push(id) }
    assert_nil h.lookup(7)
  end

  def test_tracking_expires_after_32_tokens
    prefix = (1..16).to_a
    [32,33].each do |n|
      history = History.new(prefix + (100..160).to_a + prefix)
      history.lookup(15)
      history.track(4)
      ((100..103).to_a + [999]*(n-7) + (100+n-3...100+n).to_a).each { |id| history.push(id) }
      if n == 32
        assert_equal (132..138).to_a, history.lookup(7)
      else
        assert_nil history.lookup(7)
      end
    end
  end

  def test_first_match_is_scored_on_the_draft_path
    prefix = (1..16).to_a
    [7,15].each do |limit|
      h = History.new(prefix + (100..160).to_a + prefix)
      assert_nil h.propose(limit)
      # The second token on the path is in row 3, not row 2.
      h.observe(0, 24.0, [100,999,101,102], [1,3,4], 103)
      [100,101,102,103].each { |id| h.push(id) }
      ids, parents = h.propose(limit)
      assert_equal (104...104+limit).to_a, ids
      assert_equal [nil, *(0...limit)], parents
      h.observe(4, nil, ids, [], 888)
      h.push(888)
      [106,107,108].each { |id| h.push(id) }
      assert_nil h.lookup(limit)
    end
  end

  def test_miss_falls_back_and_a_later_match_can_resume_copying
    prefix = (1..16).to_a
    h = History.new(prefix + (100..160).to_a + prefix)
    assert_nil h.propose(15)
    h.observe(0, 24.0, [100,101,102,103], [1,2,3,4], 104)
    [100,101,102,103,104].each { |id| h.push(id) }
    ids, = h.propose(15)
    refute_nil ids
    h.observe(5, nil, ids, [], 888)
    h.push(888)
    assert_nil h.propose(15)
    h.observe(6, 24.0, [999], [], 1)
    prefix.each { |id| h.push(id) }
    assert_nil h.propose(15)
    h.observe(22, 24.0, [100,101,102], [1,2,3], 103)
    [100,101,102,103].each { |id| h.push(id) }
    refute_nil h.propose(15)
  end

  def test_shadow_match_does_not_start_tracking
    prefix = (1..16).to_a
    h = History.new(prefix + (100..160).to_a + prefix)
    assert_nil h.propose(15)
    h.observe(0, 24.0, [100,101,102,103], [1,2,3,4], 999)
    [100,101,102,103,999,105,106,107].each { |id| h.push(id) }
    assert_nil h.propose(15)
  end

  def test_bonus_token_can_make_copying_worthwhile
    prefix = (1..16).to_a
    h = History.new(prefix + (100..160).to_a + prefix.first(9))
    assert_nil h.propose(15)
    h.observe(0, 24.0, [10,11,12,13,14,15,999], (1..6).to_a, 16)
    (10..16).each { |id| h.push(id) }
    assert_nil h.propose(15)
    # The draft rate is (7+4)/48. Only 5/20 exceeds it, not 4/20.
    h.observe(7, 24.0, [100,101,102,9,9,9,9], [1,2,3], 103)
    [100,101,102,103].each { |id| h.push(id) }
    refute_nil h.propose(15)
  end
end
