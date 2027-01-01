class Citri::Engine::MuseGlimmer15::RX7900XTX
  class ContextNgram
    # Whether the lookup's tokens bring more of the text per millisecond than
    # DFlash2's draft, which takes another 3.55 ms. By qkkk8402, as the lookup.
    class Comparison
      # False until the lookup has done at least as well as DFlash2, in the last
      # round where it had tokens.
      def lookup? = @lookup_ahead

      # What a round has: the lookup's tokens, if any, and DFlash2's, if it ran.
      def round(position, lookup, dflash2)
        @position, @lookup, @dflash2 = position, lookup, dflash2
      end

      # The tokens that the text went on with in that round. They tell how many
      # of the lookup's are right even if DFlash2's were used.
      def result(tokens)
        @dflash2_rate = rate(@dflash2_rate, tokens.size, DFlash2::DRAFT_MS+verify_ms(@dflash2)) if @dflash2
        return unless @lookup
        right = @lookup.zip(tokens).take_while { |a, b| a == b }.size
        @lookup_rate = rate(@lookup_rate, right+1, verify_ms(@lookup))
        @lookup_ahead = @lookup_rate >= @dflash2_rate
      end

      private

      def verify_ms(ids) = DFlash2.verify_ms(@position, ids.size > 7)

      # Tokens per millisecond. The latest round has half the weight.
      def rate(previous, tokens, ms) = previous ? (previous+tokens/ms)/2 : tokens/ms
    end
  end
end
