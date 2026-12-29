require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_glimmer'

class MuseGlimmerTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseGlimmer

  # The path of a projection of 6,656 columns for `batch` tokens.
  def route(batch, first, second = nil, rows: 19_968)
    graph = M.allocate
    graph.instance_variable_set(:@batch, batch)
    args = Array.new(16, 0)
    args[3], args[9] = 6656, rows
    graph.send(:projection_route, *[first, second].map { |type| type ? M::TILES.fetch(type).first : 0 }, args)
  end

  def test_prompt_batches_read_a_gate_and_an_up_of_two_formats
    [128, 512].each do |batch|
      assert_equal 'muse_matrix_f16', route(batch, 'IQ2_XXS')
      assert_equal 'muse_matrix_f16', route(batch, 'IQ2_XXS', 'IQ2_XXS')
      assert_equal 'muse_matrix_f16', route(batch, 'IQ2_XXS', 'IQ2_XS')
      assert_equal 'muse_matrix_f16', route(batch, 'IQ2_S', 'IQ3_S')
      # muse_matrix_f16 does not read Q2_K.
      assert_equal :tile, route(batch, 'IQ2_S', 'Q2_K')
      assert_equal :tile, route(batch, 'Q2_K', 'IQ2_S')
    end
  end
end
