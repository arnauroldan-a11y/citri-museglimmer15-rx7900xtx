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

  # A bind that fails leaves the slot as it was, unbinds what may have entered
  # and frees what it created; the next reserve tries again.
  def test_a_failed_bind_leaves_the_slot_and_can_be_retried
    made = 0
    freed = []
    calls = []
    bound = {}
    fail_bind = true
    compute = M::Compute
    stubs = { create_region: ->(_ctx, bytes, _backed = true) { "region #{made += 1} of #{bytes}" },
              add_region_memory: ->(*) { 0 },
              free_region: ->(r) { freed << [r, bound.values.include?(r)] },
              place_in_region: ->(*) { 0 }, select_region: ->(*) { 0 },
              bind_ranges: lambda do |list|
                calls << list
                ranges = list.select { |ctx, *| ctx == 'ctx 0' }
                if fail_bind
                  # The first range may have entered before the failure.
                  _, region, _, start, length = ranges.first
                  bound[[start, length]] = region
                  fail_bind = false
                  raise RuntimeError, 'Vulkan returned -1'
                end
                ranges.each do |_, region, _, start, length|
                  region ? bound[[start, length]] = region : bound.delete([start, length])
                end
                0
              end }
    originals = stubs.keys.to_h { |name| [name, compute.method(name)] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    lifetime = Object.new
    def lifetime.defer = nil
    @graphs.each_with_index { |g, i| @slots.place(g, "ctx #{i}", lifetime) }
    held = @slots.instance_variable_get(:@held)
    assert_raises(RuntimeError) { @slots.reserve(40_000) }
    assert_empty held[0]
    assert_equal 2, calls.size
    assert(calls[1].all? { |b| b[1].nil? })
    assert_equal calls[0].size, calls[1].size
    assert_equal 2, freed.size
    assert(freed.none? { |_, still_bound| still_bound })
    fail_bind = false
    @slots.reserve(40_000)
    assert_equal 2, held[0].size
    assert_equal 3, calls.size
    assert_equal held[0].sort, bound.values.uniq.sort
  ensure
    originals&.each { |name, method| compute.define_singleton_method(name, method) }
  end

  # If the ranges cannot be unbound, their memory may still be bound: it is not
  # freed.
  def test_a_failed_unbind_does_not_free_memory_that_may_still_be_bound
    made = 0
    freed = []
    compute = M::Compute
    stubs = { create_region: ->(_ctx, bytes, _backed = true) { "region #{made += 1} of #{bytes}" },
              add_region_memory: ->(*) { 0 }, free_region: ->(r) { freed << r },
              place_in_region: ->(*) { 0 }, select_region: ->(*) { 0 },
              bind_ranges: ->(*) { raise RuntimeError, 'Vulkan returned -1' } }
    originals = stubs.keys.to_h { |name| [name, compute.method(name)] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    lifetime = Object.new
    def lifetime.defer = nil
    @graphs.each_with_index { |g, i| @slots.place(g, "ctx #{i}", lifetime) }
    held = @slots.instance_variable_get(:@held)
    assert_raises(RuntimeError) { @slots.reserve(40_000) }
    assert_empty held[0]
    assert_empty freed
  ensure
    originals&.each { |name, method| compute.define_singleton_method(name, method) }
  end

  # The full memory error names the chunk whose memory was refused.
  def test_the_full_memory_error_names_the_chunk_that_failed
    made = 0
    fail_at = nil
    compute = M::Compute
    stubs = { create_region: lambda do |_ctx, bytes, _backed = true|
                made += 1
                raise RuntimeError, 'Vulkan returned -2' if made == fail_at
                "region #{made} of #{bytes}"
              end,
              add_region_memory: ->(*) { 0 }, free_region: ->(*) { 0 },
              place_in_region: ->(*) { 0 }, select_region: ->(*) { 0 }, bind_ranges: ->(*) { 0 } }
    originals = stubs.keys.to_h { |name| [name, compute.method(name)] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    lifetime = Object.new
    def lifetime.defer = nil
    @graphs.each_with_index { |g, i| @slots.place(g, "ctx #{i}", lifetime) }
    @slots.reserve(20_000)
    fail_at = made + 2
    error = assert_raises(ArgumentError) { @slots.reserve(50_000) }
    assert_match(/no memory for the K\/V past 32768 tokens/, error.message)
    assert_equal 1, @slots.instance_variable_get(:@held)[0].size
  ensure
    originals&.each { |name, method| compute.define_singleton_method(name, method) }
  end

  # A trim that cannot unbind keeps the chunks it was going to give up.
  def test_a_failed_trim_bind_keeps_the_chunks
    made = 0
    freed = []
    compute = M::Compute
    stubs = { create_region: ->(_ctx, bytes, _backed = true) { "region #{made += 1} of #{bytes}" },
              add_region_memory: ->(*) { 0 }, free_region: ->(r) { freed << r },
              place_in_region: ->(*) { 0 }, select_region: ->(*) { 0 },
              bind_ranges: ->(*) { 0 } }
    originals = stubs.keys.to_h { |name| [name, compute.method(name)] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    lifetime = Object.new
    def lifetime.defer = nil
    @graphs.each_with_index { |g, i| @slots.place(g, "ctx #{i}", lifetime) }
    @slots.reserve(40_000)
    compute.define_singleton_method(:bind_ranges) { |*| raise RuntimeError, 'Vulkan returned -1' }
    held = @slots.instance_variable_get(:@held)
    assert_raises(RuntimeError) { @slots.trim(0) }
    assert_equal 2, held[0].size
    assert_empty freed
  ensure
    originals&.each { |name, method| compute.define_singleton_method(name, method) }
  end
end
