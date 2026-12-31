require 'delegate'
require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Device memory that the verifier groups' prefill workspaces and the
  # drafter's arena use in turn, when the card cannot hold both: what only
  # each group's prefill reads (MuseVerifierGraph#prefill_ranges) sits at
  # its own offset, and the drafter's whole arena over all of them. The verifier
  # restores its spans' parameters before it prefills, and the drafter its
  # arena (from a host image) before it decodes; ResidentDrafter keeps track.
  class SharedRegion
    # The bytes that sharing saves, the region (Compute::Region) and its
    # size, known once the first arena is placed.
    attr_reader :saved_bytes, :region, :bytes

    # The sparse page that the estimate assumes (RADV's on RDNA3 since Mesa
    # 26.2; 4 KiB before).
    PAGE = 64 * 1024

    # The device memory a shared region adds to the arenas' own, which then
    # exclude the groups' shared ranges: the region less those ranges.
    def self.extra_bytes(verifiers, drafter, page = PAGE)
      shared = verifiers.sum { |g| shared_ranges(g, page).sum(&:last) }
      [shared, (drafter.arena_bytes+page-1)/page*page].max - shared
    end

    # A group's byte ranges in the region: its prefill ranges, page-aligned.
    def self.shared_ranges(graph, page)
      graph.prefill_ranges.filter_map do |first, last|
        start, stop = (first*4+page-1)/page*page, last*4/page*page
        [start, stop-start] if stop > start
      end
    end

    # slots: whether the sessions' memory is in SessionSlots, not here.
    def initialize(verifiers, drafter, slots: false)
      @verifiers, @drafter = verifiers, drafter
      @drafter_ranges = [[0, drafter.arena_bytes]]
      if slots
        first, last = drafter.session_span.map { |word| word*4 }
        @drafter_ranges = [[0, first], [last, drafter.arena_bytes-last]].reject { |_, length| length.zero? }
      end
      verifiers.each(&:check_prefill_ranges)
    end

    # Before graph's upload: binds its part of the arena to the region.
    def place(graph, ctx, lifetime)
      raise ArgumentError, 'a shared region needs a lifetime' unless lifetime
      layout(ctx, lifetime) unless @region
      offset, ranges = @placements[graph]
      return unless ranges
      Compute.check(Compute.place_in_region(ctx, @region, offset, ranges.flatten.pack('Q*')))
    end

    # After graph's upload: the host image of what the other users overwrite.
    def keep(graph, ctx)
      ranges = if graph.equal?(@drafter)
                 stop = (graph.temporaries_base || graph.arena_bytes/4)*4
                 @drafter_ranges.filter_map { |start, length| [start, [length, stop-start].min] if start < stop }
               else
                 graph.prefill_image_ranges
               end
      Compute.check(Compute.keep_image(ctx, ranges.flatten.pack('Q*'))) if @placements[graph]
    end

    private

    def layout(ctx, lifetime)
      page = Compute.region_alignment(ctx)
      raise 'the GPU cannot bind memory sparsely' if page.zero?
      @placements = {}
      at = 0
      @verifiers.each do |g|
        ranges = self.class.shared_ranges(g, page)
        next if ranges.empty?
        g.shared_spans = g.prefill_ranges
        @placements[g] = [at, ranges]
        at += ranges.sum(&:last)
      end
      @placements[@drafter] = [0, @drafter_ranges]
      @saved_bytes = at
      @bytes = [at, (@drafter_ranges.sum(&:last)+page-1)/page*page].max
      region = @region = Compute.create_region(ctx, @bytes)
      lifetime.defer { Compute.free_region(region) }
    end
  end

  # The memory of the sessions that the GPU holds: for each slot, an allocation
  # with the sessions' part (MuseGlimmer#session_span) of every graph's arena.
  # There is one slot at first; add makes more once the graphs are open. One
  # slot is in use, which means that the arenas are bound to its memory: what
  # the command buffers address stays the same. The target and the drafter keep
  # the rest of a session, in Ruby; they are the members.
  #
  # The K/V for the whole context is most of a slot (0.9 GiB of 1.0 with 262,144
  # tokens), and few sessions need it, so past the first CHUNK positions a slot
  # gets memory as its session grows (reserve) and gives it up when it holds a
  # shorter one (trim). Startup still checks that all of it would fit.
  class SessionSlots
    # Positions; a cache's chunk is whole pages (MuseGlimmer::PAGE_WORDS).
    CHUNK = 16_384

    # The bytes of a slot with all of its memory.
    def self.bytes(graphs) = graphs.sum { |g| spans(g).last }

    def self.spans(graph)
      first, last = graph.session_span || [0, 0]
      [first*4, (last-first)*4]
    end

    # A graph's ranges (start and length) of chunk n, from 1. A page that two
    # chunks share belongs to the earlier one, and one that a cache shares with
    # what follows it, to chunk 0, the slot's fixed part.
    def self.chunk(graph, n, capacity)
      return [] if n*CHUNK >= capacity
      page = MuseGlimmer::PAGE_WORDS*4
      last = (n+1)*CHUNK >= capacity
      graph.kv_ranges(n*CHUNK, [(n+1)*CHUNK, capacity].min).filter_map do |start, stop|
        start = (start+page-1)/page*page
        stop = last ? stop/page*page : (stop+page-1)/page*page
        [start, stop-start] if stop > start
      end
    end

    # The slots, the one in use, the bytes of a slot's fixed part and of all of
    # it, and its chunks (by slot, as regions).
    attr_reader :count, :current, :bytes, :full_bytes

    def initialize(graphs, capacity)
      @graphs, @count, @current = graphs, 1, 0
      @chunks = (1...(capacity+CHUNK-1)/CHUNK).map { |n| graphs.map { |g| self.class.chunk(g, n, capacity) } }
      @fixed = graphs.each_with_index.map do |g, i|
        start, length = self.class.spans(g)
        cuts = [start, *@chunks.flat_map { |ranges| ranges[i] }.sort.flat_map { |at, n| [at, at+n] }, start+length]
        cuts.each_slice(2).filter_map { |from, to| [from, to-from] if to > from }
      end
      @bytes = @fixed.flatten(1).sum(&:last)
      @full_bytes = self.class.bytes(graphs)
      @contexts = []
      @held = [[]]
      @members = []
    end

    def place(graph, ctx, lifetime)
      raise ArgumentError, 'session slots need a lifetime' unless lifetime
      i = @graphs.index { |g| g.equal?(graph) }
      return if i.nil? || @fixed[i].empty?
      unless @region
        region = @region = Compute.create_region(ctx, @bytes)
        grown = @grown = Compute.create_region(ctx, @full_bytes, false)
        lifetime.defer do
          [region, grown, *@held.flatten].each { |r| Compute.free_region(r) }
          @held.each(&:clear)
        end
      end
      @contexts[i] = ctx
      Compute.check(Compute.place_in_region(ctx, @region, @fixed.first(i).flatten(1).sum(&:last), @fixed[i].flatten.pack('Q*')))
      ranges = @chunks.flat_map { |chunk| chunk[i] }
      Compute.check(Compute.place_in_region(ctx, @grown, 0, ranges.flatten.pack('Q*'))) unless ranges.empty?
    end

    def keep(graph, ctx); end

    def join(member) = @members << member

    # Another slot; false when the GPU has no memory for it.
    def add
      return false unless Compute.add_region_memory(@region).zero?
      @count += 1
      @held << []
      true
    end

    def use(slot)
      return if slot == @current
      raise RangeError, "there is no session slot #{slot}" unless slot.between?(0, @count-1)
      @members.each { |member| member.leave_slot(@current) }
      Compute.check(Compute.select_region(@region, slot))
      bind(0...[@held[@current].size, @held[slot].size].max, slot)
      @members.each { |member| member.enter_slot(slot) }
      @current = slot
    end

    # Memory for positions 0...positions of the slot in use.
    def reserve(positions)
      held = @held[@current]
      wanted = [(positions+CHUNK-1)/CHUNK - 1, @chunks.size].min
      return if held.size >= wanted
      first = held.size
      created = []
      begin
        created << Compute.create_region(@contexts.compact.first, @chunks[first+created.size].flatten(1).sum(&:last)) while first+created.size < wanted
      rescue RuntimeError => e
        created.each { |region| Compute.free_region(region) }
        raise ArgumentError, "GPU memory is full: no memory for the K/V past #{(first+created.size)*CHUNK} tokens (#{e.message})"
      end
      begin
        bind(first...wanted, @current, held + created)
      rescue => e
        begin
          bind(first...wanted, @current) # back to no memory what may have entered
          created.each { |region| Compute.free_region(region) }
        rescue
          # They may still be bound: their memory is not freed.
        end
        raise e
      end
      held.concat(created)
    end

    # Gives up what the slot in use holds past those positions and the chunk
    # after them.
    def trim(positions)
      held = @held[@current]
      kept = (positions+CHUNK-1)/CHUNK
      return if held.size <= kept
      freed = held.slice!(kept..)
      begin
        bind(kept...kept+freed.size, @current)
      rescue
        held.concat(freed)
        raise
      end
      freed.each { |region| Compute.free_region(region) }
    end

    private

    # Binds chunks (of @chunks) to what regions holds for them, if anything,
    # in ascending order per context.
    def bind(chunks, slot, regions = @held[slot])
      bindings = @contexts.each_with_index.flat_map do |ctx, i|
        next [] unless ctx
        chunks.flat_map do |n|
          at = @chunks[n].first(i).flatten(1).sum(&:last)
          @chunks[n][i].map { |start, length| [ctx, regions[n], at, start, length].tap { at += length } }
        end.sort_by { |b| b[3] }
      end
      Compute.check(Compute.bind_ranges(bindings))
    end
  end

  # amdgpu's count of the VRAM in use on the GPU at a PCI address, which
  # drops some time after memory is freed: before memory goes to another
  # user, wait until the count shows the freeing.
  class VRAMCounter
    # What the count may stay above the expected value by (the driver's
    # and other processes' allocations meanwhile).
    SLACK = 64 * 2**20
    TIMEOUT = 2.0
    attr_reader :address

    def initialize(address)
      @address = address
      path = "/sys/bus/pci/devices/#{address}/mem_info_vram_used"
      @path = path if address && File.readable?(path)
    end

    def used = @path ? File.read(@path).to_i : 0

    # Waits until the block accepts the count, or TIMEOUT.
    def wait
      return unless @path
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + TIMEOUT
      until yield(used)
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
          warn 'warning: freed GPU memory has not come back yet'
          return
        end
        sleep 0.005
      end
    end
  end

  # The drafter of a shared region, for the prompt cache: out of the region
  # while the target prefills or an image is encoded, back before decoding. Its
  # K/V rings are saved, unless they stay on the device (in SessionSlots).
  # deferred holds the positions first...last whose features wait in the
  # target's feature ring. A snapshot taken while they wait resets the
  # drafter on restore (the core documents this for intermediate segments).
  class ResidentDrafter < SimpleDelegator
    RESET = [[].freeze, :reset].freeze
    attr_accessor :deferred

    def initialize(draft, rings_stay: false)
      super(draft)
      @rings_stay = rings_stay
      @resident = true
      @saved = nil
      @deferred = nil
    end

    def resident? = @resident

    def snapshot(**slot)
      return __getobj__.snapshot(**slot) if @resident || @rings_stay
      return RESET if !@saved || (@deferred && @deferred.first < @deferred.last)
      @saved
    end

    # Moving the drafter out uses its staging too, so without rings that stay,
    # nothing may be left there.
    def begin_snapshot(**slot)
      return __getobj__.begin_snapshot(**slot) if @rings_stay
      saved = snapshot(**slot)
      -> { saved }
    end

    def rewind(snapshot, **slot)
      snapshot = nil if snapshot&.last == :reset
      @deferred = nil
      @resident || @rings_stay ? __getobj__.rewind(snapshot, **slot) : @saved = snapshot
    end

    def flush_injection
      __getobj__.flush_injection if @resident
    end

    # The rings at the deferred range's start no longer reach it.
    def forget_rings
      @saved = nil
    end

    def evict
      return unless @resident
      __getobj__.flush_injection
      @saved = __getobj__.snapshot unless @rings_stay
      @resident = false
    end

    def restore
      return if @resident
      __getobj__.restore_image
      __getobj__.rewind(@saved) unless @rings_stay
      @saved = nil
      @resident = true
    end
  end
end
