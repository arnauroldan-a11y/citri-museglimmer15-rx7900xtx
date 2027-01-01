require_relative 'dflash2'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Propose one continuation of the current suffix. When no match qualifies,
  # leave the round entirely to DFlash2.
  class ContextNgram
    WINDOW = 65_536
    MAX_HITS = 64
    MAX_MATCH = 24
    DISTANCE = 2048
    IMAGE = [-1].pack('l<').freeze

    def initialize(ids)
      # Image placeholders may exceed 32 bits. Preserve a separator.
      @text = ids.last(WINDOW).map { |id| id.negative? ? -1 : id }.pack('l<*')
    end

    def push(id)
      @text << [id].pack('l<')
      @text = @text.byteslice(-4*WINDOW, 4*WINDOW) if @text.bytesize >= 8*WINDOW
      @offset = nil if @offset && (@remaining -= 1) < 0
    end

    # Start with DFlash2. Even on a draft round we can score a possible
    # copy against the target tokens, without running a second verification.
    def propose(limit)
      @candidate = lookup(limit)
      [@candidate, [nil, *(0...@candidate.size)]] if @candidate && @prefer_copy
    end

    def observe(position, draft_ms, ids, path, next_id)
      matched = path.size
      if draft_ms
        @draft_rate = rate(@draft_rate, matched, draft_ms)
        return unless @candidate
        matched = matches(ids, path, next_id)
      else
        track(matched)
      end
      cost = DFlash2.verify_ms(position, @candidate.size > 7)
      @copy_rate = rate(@copy_rate, matched, cost)
      @prefer_copy = @copy_rate >= @draft_rate
    end

    # Each round advances by the accepted path plus one target token.
    # Give the latest tokens/ms estimate half the weight after the first.
    def rate(previous, accepted, ms)
      current = (accepted+1.0)/ms
      previous ? (previous+current)/2 : current
    end

    def matches(ids, path, next_id)
      path.each_with_index do |row, i|
        return i unless @candidate[i] == ids[row-1]
      end
      @candidate[path.size] == next_id ? path.size+1 : path.size
    end
    private :rate, :matches

    def lookup(limit)
      @source = nil
      n = @text.bytesize/4
      floor = [0, n-WINDOW].max
      return if n < 9
      # Search newest first. Leave room for at least six following tokens.
      key = @text.byteslice(-12, 12)
      from = (n-9)*4
      hits = best = 0
      ids = nil
      while hits < MAX_HITS && from >= floor*4
        hit = @text.rindex(key, from)
        break unless hit && hit >= floor*4
        from = hit-1
        next unless hit%4 == 0
        hits += 1
        pos = hit/4+3
        length = 3
        while length < MAX_MATCH && pos-length > floor
          word = @text.byteslice(4*(pos-length-1), 4)
          break if word == IMAGE || word != @text.byteslice(4*(n-length-1), 4)
          length += 1
        end
        next if length <= best
        distance = n-pos
        # After a small edit we may still be close to the last copied span.
        tracked = @offset && (distance-@offset).abs <= 8
        next unless tracked || length >= (distance < DISTANCE ? 16 : 8)
        path = @text.byteslice(4*pos, 4*limit).unpack('l<*').take_while { |id| id >= 0 }
        next if path.size < 6
        best, ids, @source = length, path, distance
        break if best == MAX_MATCH
      end
      ids
    end

    def track(accepted)
      return unless @source
      @offset = accepted >= 4 ? @source : nil
      @remaining = 32
    end
  end
end
