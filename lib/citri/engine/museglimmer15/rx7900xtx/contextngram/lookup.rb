class Citri::Engine::MuseGlimmer15::RX7900XTX
  class ContextNgram
    # Guesses how a text goes on from where its last tokens occurred before. It
    # is by qkkk8402, from
    # https://github.com/kazuho/citri-museglimmer15-rx7900xtx/pull/46.
    class Lookup
      WINDOW = 65_536
      MAX_HITS = 64
      MAX_MATCH = 24
      DISTANCE = 2048
      IMAGE = [-1].pack('l<').freeze

      def initialize
        @text = ''.b
      end

      # The next tokens of the text.
      def add(ids)
        # Image placeholders may exceed 32 bits. Preserve a separator.
        @text << ids.last(WINDOW).map { |id| id.negative? ? -1 : id }.pack('l<*')
        @text = @text.byteslice(-4*WINDOW, 4*WINDOW) if @text.bytesize >= 8*WINDOW
        @offset = nil if @offset && (@remaining -= ids.size) < 0
      end

      # Up to limit tokens that may come next, or nil when no match qualifies.
      def propose(limit)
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

      # How many tokens of the last proposal were right.
      def accepted(count)
        @offset = count >= 4 ? @source : nil
        @remaining = 32
      end
    end
  end
end
