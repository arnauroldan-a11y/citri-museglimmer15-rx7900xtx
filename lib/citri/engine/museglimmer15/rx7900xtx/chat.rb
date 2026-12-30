require_relative 'base'
require 'base64'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # The tokens of a rendered chat, and the images in its messages.
  class Chat
    # Message text is marked in the rendered prompt with bytes that valid UTF-8
    # never contains, so that the tokens of its text are never read as the
    # template's delimiters (see Chat.tokens).
    OPEN = "\xFF".b.freeze
    CLOSE = "\xFE".b.freeze

    # Angle-bracket delimiters without interior brackets cannot overlap.
    # Scan the unmarked bytes once and hand the matches to the existing
    # tokenizer, which still enforces the boundaries of message text.
    class SpecialIndex
      # Possessive, as backtracking takes memory for each byte. What ends in
      # another way than |> is not in the index.
      DELIMITER = /<\|[^<>]++>/n

      def initialize(entries)
        @entries = entries.freeze
      end

      def candidates(text)
        found = {}
        text.scan(DELIMITER) do |key|
          entry = @entries[key]
          found[key] = entry if entry
        end
        found.values
      end
    end
    private_constant :SpecialIndex

    def self.index_specials(specials)
      entries = {}
      specials.each do |entry|
        id, special, user_defined = entry
        key = special.b
        return specials unless id.is_a?(Integer) && /\A<\|[^<>]+\|>\z/n.match?(key) && !entries.key?(key)

        entries[key.freeze] = [id, key, user_defined].freeze
      end
      SpecialIndex.new(entries)
    end

    # The tokens of a rendered prompt. As llama.cpp does, the text of
    # special tokens (SPECIALS, from Vocab.specials) is matched first, longest
    # first, and the text between them is tokenized as ordinary text. Within
    # message text only user-defined tokens are matched, as llama.cpp does when
    # not parsing special tokens, so that a message can mention <|im_end|>
    # without ending itself. Without such mentions, the tokens are those of the
    # unmarked prompt tokenized whole. start: the byte of the prompt to start
    # at, when the tokens before it are known.
    def self.tokens(vocab, specials, marked, start: 0)
      if start.positive?
        rest = marked.byteslice(start..)
        marked = inside_message?(marked, start) ? OPEN + rest : rest
      end
      text = +''.b
      spans = []
      position = 0
      while (open = marked.index(OPEN, position))
        close = marked.index(CLOSE, open + 1) or raise ArgumentError, 'unterminated message text'
        text << marked.byteslice(position, open - position)
        spans << [text.bytesize, text.bytesize + close - open - 1]
        text << marked.byteslice(open + 1, close - open - 1)
        position = close + 1
      end
      text << marked.byteslice(position, marked.bytesize - position)
      specials = specials.candidates(text) if specials.is_a?(SpecialIndex)
      inside = ->(from, to) do
        i = spans.bsearch_index { |_, finish| finish > from }
        i && spans[i][0] < to
      end
      pieces = [[0, text.bytesize]]
      specials.each do |id, special, user_defined|
        needle = special.b
        next if needle.empty? || !text.include?(needle)
        pieces = pieces.flat_map do |piece|
          next [piece] if piece.is_a?(Integer)
          from, to = piece
          out = []
          search = from
          while (match = text.index(needle, search)) && match + needle.bytesize <= to
            unless user_defined || !inside.(match, match + needle.bytesize)
              search = match + 1
              next
            end
            out << [from, match] if match > from
            out << id
            from = search = match + needle.bytesize
          end
          out << [from, to] if to > from
          out
        end
      end
      head, tail = tokens_around(vocab)
      head = [] if start.positive?
      head + pieces.flat_map do |piece|
        next [piece] if piece.is_a?(Integer)
        Vocab.tokens(vocab, text.byteslice(piece[0], piece[1] - piece[0]).force_encoding(Encoding::UTF_8), false, false)
      end + tail
    end

    # The tokens that the vocabulary adds before and after a text.
    def self.tokens_around(vocab)
      ids = Vocab.tokens(vocab, 'a', true, true)
      bare = Vocab.tokens(vocab, 'a', false, false)
      cut = ids.each_cons(bare.size).find_index(bare) || 0
      [ids.first(cut), ids.drop(cut + bare.size)]
    end

    # Whether the byte is in message text.
    def self.inside_message?(marked, byte)
      return false if byte.zero?
      (marked.rindex(OPEN, byte-1) || -1) > (marked.rindex(CLOSE, byte-1) || -1)
    end

    # Finds the byte of a rendered prompt where one of its tokens starts, for
    # the prompt cache. special_sizes: the bytes of the special tokens by ID.
    # known, size: a number of tokens and where the next one starts, to count
    # from; each answer takes their place. limit: the last token that it can
    # tell of (an image's first).
    class Offsets
      def initialize(vocab, special_sizes, marked, ids, known: 0, size: 0, limit: nil)
        @vocab, @special_sizes, @marked, @ids = vocab, special_sizes, marked, ids
        @known, @size, @limit = known, size, limit || ids.size
      end

      # Nil in the middle of a character too.
      def call(n)
        return if n > @limit
        # The tokens before the text are none of its bytes.
        from, byte = n >= @known && @known.positive? ? [@known, @size] : [Chat.tokens_around(@vocab).first.size, 0]
        return if n < from
        left = @ids[from...n].sum { |id| @special_sizes[id] || Vocab.piece(@vocab, id).bytesize }
        inside = Chat.inside_message?(@marked, byte)
        while (mark = @marked.index(inside ? CLOSE : OPEN, byte)) && byte+left > mark
          left -= mark-byte
          byte = mark+1
          inside = !inside
        end
        byte += left
        return if byte < @marked.bytesize && @marked.getbyte(byte) & 0xC0 == 0x80
        @known, @size = n, byte
        byte
      end
    end

    # Images arrive inline as data URLs: the server fetches nothing.
    def self.image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url.to_s)
      raise ArgumentError, 'expected an image as a base64 data URL' unless match
      Base64.decode64(match[1])
    end
  end
end
