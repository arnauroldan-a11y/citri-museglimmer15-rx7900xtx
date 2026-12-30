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

  Tensor = Citri::Engine::MuseGlimmer15::RX7900XTX::GGUF::Tensor

  # A graph over tensors given as name => [type, rows], all of 6,656 columns.
  def graph(tensors)
    all = tensors.to_h { |name, (type, rows)| [name, Tensor.new(name, [6656, rows], type, 0)] }
    model = Struct.new(:tensors).new(all)
    [M.allocate.tap { |g| g.define_singleton_method(:weight_model) { |_| model } }, all]
  end

  def test_importance_matrix_formats_are_stored_dense
    g, tensors = graph('blk.0.ffn_down.weight' => ['IQ3_S', 6656], 'blk.0.attn_q.weight' => ['IQ2_S', 6656],
                       'blk.0.attn_k.weight' => ['Q5_K', 256], 'blk.0.attn_output.weight' => ['Q5_K', 6656],
                       'blk.0.attn_v.weight' => ['Q2_K', 256], 'blk.1.attn_q.weight' => ['IQ2_S', 6656 + 32])
    layouts = tensors.values.map { |t| g.send(:weight_layout, t) }
    # Only the importance-matrix formats, and whole groups of 64 rows.
    assert_equal [:dense, :dense, :compact, :compact, nil, :compact], layouts
    assert_equal [32+21+M::DENSE_UNITS, 32+22+M::DENSE_PLAIN], tensors.values.first(2).map { |t| g.send(:projection_format, t) }
  end

  def test_gate_and_up_are_stored_alike
    { %w[IQ2_XXS IQ2_XS] => :dense, %w[IQ2_XXS IQ2_XXS] => :dense, %w[IQ2_XXS Q5_K] => :compact, %w[Q5_K IQ2_XXS] => :compact }.each do |types, layout|
      g, tensors = graph('blk.0.ffn_gate.weight' => [types[0], 19_968], 'blk.0.ffn_up.weight' => [types[1], 19_968])
      assert_equal [layout]*2, tensors.values.map { |t| g.send(:weight_layout, t) }, types.join('+')
    end
  end
end
