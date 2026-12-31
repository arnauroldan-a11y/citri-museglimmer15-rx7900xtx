require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_speculative'

class ContextNgramTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  History = M::ContextNgram

  def test_short_prompt_and_packed_alignment
    (0..3).each { |size| assert_nil History.new([1]*size).propose(7) }
    # The suffix occurs one byte into the first packed word.
    prefix = (1..16).to_a
    assert_nil History.new(prefix.map { |id| id << 8 } + [0]*16 + prefix).propose(15)
  end

  def test_matching_and_continuation_stop_at_images
    prefix = (1..16).to_a
    image = -(1 << 48)
    assert_nil History.new(prefix + [image] + [1]*8 + prefix).propose(15)
    ids, = History.new(prefix + [42]*6 + [image] + prefix).propose(15)
    assert_equal [42]*6, ids
    split = prefix.first(8) + [image] + prefix.last(8)
    assert_nil History.new(split + [70]*15 + split).propose(15)
  end

  def test_window_expires_matches_even_after_compaction
    prefix = (1..16).to_a
    history = History.new(prefix + [42]*(History::WINDOW-prefix.size))
    (History::WINDOW-prefix.size).times { history.push(0) }
    prefix.each { |id| history.push(id) }
    assert_nil history.propose(15)
    (100..115).each { |id| history.push(id) }
    prefix.each { |id| history.push(id) }
    assert_equal (100..106).to_a, history.propose(7).first
  end

  def test_distance_threshold_and_row_limit
    prefix = (1..8).to_a
    near = prefix + [42]*(2047-prefix.size) + prefix
    assert_nil History.new(near).propose(7)
    far = prefix + [42]*(2048-prefix.size) + prefix
    [7,15].each do |limit|
      ids, parents = History.new(far).propose(limit)
      assert_equal [42]*limit, ids
      assert_equal [nil, *(0...limit)], parents
    end
  end

  def test_longest_match_then_most_recent
    prefix = (1..20).to_a
    text = prefix + [41]*15 + prefix + [42]*15 + prefix.last(16) + [43]*15
    assert_equal [42]*15, History.new(text+prefix).propose(15).first
  end

  def test_tracking_resumes_after_edit_and_stops_after_miss
    prefix = (1..16).to_a
    h = History.new(prefix + (100..160).to_a + prefix)
    assert_equal (100..114).to_a, h.propose(15).first
    h.observe(4)
    [100,101,102,103,999,105,106,107].each { |id| h.push(id) }
    assert_equal (108..114).to_a, h.propose(7).first
    h.observe(0)
    [888,109,110,111].each { |id| h.push(id) }
    assert_nil h.propose(7)
  end

  def test_tracking_expires_after_32_tokens
    prefix = (1..16).to_a
    [32,33].each do |n|
      history = History.new(prefix + (100..160).to_a + prefix)
      history.propose(15)
      history.observe(4)
      ((100..103).to_a + [999]*(n-7) + (100+n-3...100+n).to_a).each { |id| history.push(id) }
      if n == 32
        assert_equal (132..138).to_a, history.propose(7).first
      else
        assert_nil history.propose(7)
      end
    end
  end
end
