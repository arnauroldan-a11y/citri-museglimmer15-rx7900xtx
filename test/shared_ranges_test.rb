require 'minitest/autorun'
require 'citri/engine/museglimmer15/rx7900xtx/shared_region'

class SharedRangesTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX

  def test_saved_bytes_is_the_sum_minus_the_largest
    a, b, c = Object.new, Object.new, Object.new
    ranges = M::SharedRanges.new({ a => [0, 64], b => [0, 64], c => [0, 32] })
    assert_equal (64 + 64 + 32 - 64) * 4, ranges.saved_bytes
  end

  def test_one_arena_saves_nothing
    ranges = M::SharedRanges.new({ Object.new => [10, 42] })
    assert_equal 0, ranges.saved_bytes
  end
end
