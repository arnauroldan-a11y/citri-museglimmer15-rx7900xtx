require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_verifier'

class MuseVerifierTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  MODES = M::MuseVerifierGraph::WIDTH_MODES

  class Probe < M::MuseVerifier
    attr_reader :calls, :position, :tokens

    def initialize(batch: 512, capacity: 4096, wide: true)
      @tail_widths = M::MuseVerifierGraph::TAIL_MODES.keys
      @batch, @capacity, @position, @tokens, @wide, @calls = batch, capacity, 0, [], wide, []
    end

    def widest = @wide ? 16 : 8

    private

    def forward(ids, mode, head, pad: ids.size)
      raise 'prefill must not run the head' if head
      @calls << [ids.size, mode, pad]
      @position += ids.size
    end
  end

  def test_short_tail_uses_sixteen_rows_when_wide
    (1...M::MuseVerifier::TAIL_BATCH).each do |n|
      probe = Probe.new(wide: true)
      yielded = []
      probe.prefill((1..n).to_a, tails: true) { |pos, count| yielded << [pos, count] }
      expected = (1..n).each_slice(16).map do |chunk|
        width = chunk.size > 8 ? 16 : chunk.size
        [chunk.size, width == 1 ? 0 : MODES.fetch(width), width]
      end
      assert_equal expected, probe.calls, "n=#{n}"
      assert_equal n, probe.position
      assert_equal (1..n).to_a, probe.tokens
      assert_equal n, yielded.sum(&:last)
      pos = 0
      yielded.each do |first, count|
        assert_equal pos, first
        pos += count
      end
    end
  end

  def test_short_tail_stays_at_eight_rows_when_narrow
    (1...M::MuseVerifier::TAIL_BATCH).each do |n|
      probe = Probe.new(wide: false)
      probe.prefill((1..n).to_a, tails: true)
      expected = (1..n).each_slice(8).map do |chunk|
        [chunk.size, chunk.size == 1 ? 0 : MODES.fetch(chunk.size), chunk.size]
      end
      assert_equal expected, probe.calls, "n=#{n}"
      assert_equal n, probe.position
    end
  end

  def test_batched_prefill_is_unchanged
    probe = Probe.new(wide: true)
    probe.prefill(Array.new(512 + 12, 1), tails: true)
    assert_equal [[512, 1, 512], [12, MODES.fetch(16), 16]], probe.calls

    probe = Probe.new(wide: true)
    probe.prefill(Array.new(12, 1), tails: false)
    assert_equal [[12, 1, 512]], probe.calls
  end

  def test_batched_tail_takes_the_narrowest_batch
    (64..512).each do |n|
      width = (n+63)/64*64
      mode = M::MuseVerifierGraph::TAIL_MODES.fetch(width, 1)
      probe = Probe.new
      probe.prefill(Array.new(512 + n, 1), tails: true)
      assert_equal [[512, 1, 512], [n, mode, width]], probe.calls
    end
    probe = Probe.new(batch: 256)
    probe.prefill(Array.new(200, 1), tails: true)
    assert_equal [[200, 1, 256]], probe.calls
  end

  def test_compact_groups_keep_whole_tiles
    graph = M::MuseVerifierGraph.allocate
    graph.instance_variable_set(:@variants, { [M::MuseGlimmer::STRIP_FORMAT, 0] => 3, [32, 0] => 4 })
    assert_equal [128, 256, 384], graph.tail_widths
    probe = Probe.new
    probe.instance_variable_set(:@tail_widths, graph.tail_widths)
    probe.prefill(Array.new(129, 1), tails: true)
    assert_equal [[129, M::MuseVerifierGraph::TAIL_MODES.fetch(256), 256]], probe.calls
  end

  def test_strip_projection_panels
    graph = M::MuseVerifierGraph.allocate
    strip = M::MuseGlimmer::STRIP_FORMAT
    graph.instance_variable_set(:@variants, { [strip, 0] => 3, [strip, strip] => 4 })
    graph.instance_variable_set(:@prompt_kernels, {})
    graph.instance_variable_set(:@fused_stats, {})
    graph.instance_variable_set(:@swiglu_stats, { 4096 => 80 })
    graph.instance_variable_set(:@strides, { 80 => 256 })
    def graph.swiglu_stats_op(*) = [0, 1, [26, 0, 0, 0, 0, 0, 70]]
    graph.tail_widths.push(512).each do |width|
      graph.instance_variable_set(:@batch, width)
      ops = graph.instance_variable_set(:@prompt_dispatches, [])
      [3, 4].each do |id|
        args = [0, 0, 0, 6656, 10, id == 3 ? 0 : 20, 0, 0, 0, 4096] + [0]*6
        graph.send(:schedule_projection, id, 1, args)
      end
      matrix, fused = ops
      tile = width <= 192 ? 32 : 64
      assert_equal [4096/tile, width/tile], matrix[2, 2]
      assert_equal [4096/(width <= 128 ? 32 : 64), width/64], fused[2, 2]
    end
  end

  # The tokens each row's penalties count, as written for the output head.
  def penalized(history, ids, parents)
    verifier = Probe.new
    seen = parents ? verifier.send(:branch_words, ids.size, 16, parents).last : verifier.send(:chain_words, ids.size, 16)
    written = nil
    arena = Object.new
    arena.define_singleton_method(:[]=) { |_, _, data| written = data }
    head = M::MuseGlimmer.allocate
    head.instance_variable_set(:@penalty_input, 0)
    head.write_penalties(arena, M::Sampling.new(presence_penalty: 0.25, repetition_penalty: 1.5), history, ids, seen.unpack('L<*'))
    size = M::Sampling::HISTORY
    written.unpack("L<#{size}e2"*ids.size).each_slice(size+2).map do |row|
      assert_equal [0.25, 1.5], row.last(2)
      row.first(size) - [0xffffffff]
    end
  end

  def test_penalties_count_the_tokens_of_a_rows_own_branch
    assert_equal [[7, 1], [7, 1, 2], [7, 1, 2, 3], [7, 1, 4], [7, 1, 4, 5]], penalized([7], [1, 2, 3, 4, 5], [nil, 0, 1, 0, 3])
    assert_equal [[7, 1], [7, 1, 2], [7, 1, 2, 3]], penalized([7], [1, 2, 3], nil)
    # The oldest tokens leave, and none counts twice.
    history = (100...100+M::Sampling::HISTORY).to_a
    assert_equal [history.drop(1)+[1], history.drop(2)+[1, 2], history.drop(2)+[1]], penalized(history, [1, 2, 1], [nil, 0, 0])
    assert_equal [[], []], penalized(nil, [1, 2], nil)
  end

  def test_unfused_gate_and_up_use_the_small_matrix_grid
    graph = M::MuseVerifierGraph.allocate
    strip = M::MuseGlimmer::STRIP_FORMAT
    graph.instance_variable_set(:@batch, 192)
    graph.instance_variable_set(:@variants, { [strip, strip] => 4 })
    kernels = graph.instance_variable_set(:@prompt_kernels, {})
    ops = graph.instance_variable_set(:@prompt_dispatches, [])
    graph.instance_variable_set(:@gate_up_rows, { 4096 => [80, 90] })
    def graph.swiglu_stats_op(*) = nil
    def graph.prompt_op(*) = nil
    graph.send(:schedule_projection, 4, 1, [0, 0, 0, 6656, 10, 20, 0, 0, 0, 4096] + [0]*6)
    assert_equal 2, ops.size
    ops.each do |kernel, _, rows, tokens|
      assert_equal 'muse_matrix_int8_small', kernels.key(kernel).first
      assert_equal [4096/32, 192/32], [rows, tokens]
    end
  end

  def test_fused_fp16_keeps_both_weight_formats
    graph = M::MuseVerifierGraph.allocate
    formats = %w[IQ2_S IQ3_S].map { |type| M::MuseGlimmer::TILES.fetch(type).first }
    graph.instance_variable_set(:@batch, 128)
    graph.instance_variable_set(:@variants, { formats => 4 })
    kernels = graph.instance_variable_set(:@prompt_kernels, {})
    ops = graph.instance_variable_set(:@prompt_dispatches, [])
    graph.instance_variable_set(:@fused_stats, {})
    graph.instance_variable_set(:@swiglu_stats, { 4096 => 80 })
    graph.instance_variable_set(:@strides, { 80 => 256 })
    def graph.expanded_codes(*) = 123
    def graph.swiglu_stats_op(*) = [0, 1, [26, 0, 0, 0, 0, 0, 70]]
    graph.send(:schedule_projection, 4, 1, [0, 0, 0, 6656, 10, 20, 0, 0, 0, 4096] + [0]*6)
    assert_equal ['muse_matrix_f16_swiglu', formats], kernels.key(ops.last.first).first(2)
    assert_equal [4096/64, 1], ops.last[2, 2]
  end

  def test_attention_wave_selection
    graph = M::MuseVerifierGraph.allocate
    graph.instance_variable_set(:@variants, { [M::MuseGlimmer::STRIP_FORMAT, 0] => 3 })
    [[64, 2, 4], [128, 2, 8], [192, 2, 4], [256, 2, 16], [320, 4, 8], [384, 4, 8], [448, 4, 16], [512, 4, 16]].each do |width, ring, full|
      graph.instance_variable_set(:@batch, width)
      assert_equal ["muse_prompt_attention#{ring}", ring], graph.send(:prefill_attention_variant, 2048, 16)
      assert_equal ["muse_prompt_attention_kv#{full}", full], graph.send(:prefill_attention_variant, 0, 16)
      assert_nil graph.send(:prefill_attention_variant, 0, 8) if full == 16
    end
    [2, 8, 16, 32].each do |width|
      graph.instance_variable_set(:@batch, width)
      assert_nil graph.send(:prefill_attention_variant, 0, 16)
      assert_nil graph.send(:prefill_attention_variant, 2048, 16)
    end
    graph.instance_variable_set(:@batch, 512)
    graph.instance_variable_set(:@variants, {[:compact] => 1})
    assert_nil graph.send(:prefill_attention_variant, 0, 16)
  end
end
