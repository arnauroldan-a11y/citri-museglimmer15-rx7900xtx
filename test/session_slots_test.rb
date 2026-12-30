require 'minitest/autorun'
require 'citri/engine/museglimmer15/rx7900xtx/muse_verifier'
require 'citri/engine/museglimmer15/rx7900xtx/shared_region'

class SessionSlotsTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  PAGE = 64 * 1024
  CAPACITY = 100_000

  # Two caches of stride words per position between other session memory, none
  # of them aligned to pages.
  Toy = Struct.new(:first, :stride) do
    def caches = [first+100, first+100+CAPACITY*stride+7000]
    def kv_ranges(from, to) = caches.map { |at| [(at+from*stride)*4, (at+to*stride)*4] }

    def session_span
      last = caches.last+CAPACITY*stride+300
      [first, (last+PAGE/4-1)/(PAGE/4)*(PAGE/4)]
    end
  end

  def setup
    @graphs = [Toy.new(PAGE/4*3, 40), Toy.new(PAGE/4*9, 35)]
    @slots = M::SessionSlots.new(@graphs, CAPACITY)
    @fixed, @chunks = %i[@fixed @chunks].map { |name| @slots.instance_variable_get(name) }
  end

  def test_chunks_and_the_fixed_part_cover_the_span_once
    @graphs.each_with_index do |g, i|
      start, length = M::SessionSlots.spans(g)
      at = start
      (@fixed[i] + @chunks.flat_map { |ranges| ranges[i] }).sort.each do |from, bytes|
        assert_equal at, from
        assert_equal [0, 0], [from % PAGE, bytes % PAGE]
        at += bytes
      end
      assert_equal start+length, at
    end
    assert_operator @slots.bytes, :<, @slots.full_bytes
    assert_equal M::SessionSlots.bytes(@graphs), @slots.full_bytes
  end

  def test_positions_have_memory_once_reserved
    chunk = M::SessionSlots::CHUNK
    [1, chunk, chunk+1, 50_000, CAPACITY].each do |positions|
      held = [(positions+chunk-1)/chunk - 1, @chunks.size].min
      @graphs.each_with_index do |g, i|
        ranges = (@fixed[i] + @chunks.first(held).flat_map { |c| c[i] }).sort
        g.kv_ranges(0, positions).each do |from, to|
          ranges.each { |at, bytes| from = [from, at+bytes].max if at <= from }
          assert_operator from, :>=, to
        end
      end
    end
  end

  # Slots get memory as they grow, keep their own when they take turns, and
  # give up what a shorter session leaves.
  def test_slots_grow_and_shrink
    calls = []
    made = 0
    compute = M::Compute
    stubs = { create_region: ->(_ctx, bytes, _backed = true) { "region #{made += 1} of #{bytes}" },
              add_region_memory: ->(region) { calls << [:add, region] and 0 },
              free_region: ->(r) { calls << [:free, r] }, place_in_region: ->(*) { 0 },
              select_region: ->(*) { 0 }, bind_ranges: ->(list) { calls << [:bind, list] and 0 } }
    originals = stubs.keys.to_h { |name| [name, compute.method(name)] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    lifetime = Object.new
    def lifetime.defer = nil
    @graphs.each_with_index { |g, i| @slots.place(g, "ctx #{i}", lifetime) }
    assert @slots.add
    assert_equal [1, true], [calls.count { |c| c[0] == :add }, @slots.count == 2]
    held = @slots.instance_variable_get(:@held)
    assert_equal [[], []], held
    calls.clear
    @slots.reserve(10)
    assert_empty calls
    @slots.reserve(40_000)
    assert_equal [2, 0], held.map(&:size)
    first = held[0].dup
    @slots.use(1)
    assert(calls.last.last.all? { |_, region, *| region.nil? })
    @slots.reserve(20_000)
    @slots.use(0)
    assert_equal [2, 1], held.map(&:size)
    assert_equal first, calls.last.last.map { |b| b[1] }.uniq
    @slots.trim(30_000)
    assert_equal [2, 1], held.map(&:size)
    freed = []
    compute.define_singleton_method(:free_region) { |r| freed << r and nil }
    @slots.trim(0)
    assert_equal [0, 1], held.map(&:size)
    assert_equal first, freed
  ensure
    originals&.each { |name, method| compute.define_singleton_method(name, method) }
  end

  # No memory for a chunk: a clean error and the slot keeps what it had.
  def test_a_chunk_without_memory_raises_cleanly
    made = 0
    freed = []
    compute = M::Compute
    stubs = { create_region: ->(_ctx, bytes, _backed = true) { (made += 1) > 3 ? raise(RuntimeError, 'Vulkan returned -2') : "region #{made} of #{bytes}" },
              free_region: ->(r) { freed << r }, place_in_region: ->(*) { 0 }, select_region: ->(*) { 0 },
              bind_ranges: ->(*) { 0 } }
    originals = stubs.keys.to_h { |name| [name, compute.method(name)] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    lifetime = Object.new
    def lifetime.defer = nil
    @graphs.each_with_index { |g, i| @slots.place(g, "ctx #{i}", lifetime) }
    held = @slots.instance_variable_get(:@held)
    error = assert_raises(ArgumentError) { @slots.reserve(40_000) }
    assert_match(/GPU memory is full/, error.message)
    assert_empty held[0]
    assert_equal 1, freed.size
  ensure
    originals&.each { |name, method| compute.define_singleton_method(name, method) }
  end
end
