require_relative 'base'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # What may come next in a Muse Glimmer reply when the request has tools, so
  # that its function calls can be read (MuseChat#parse_call): a message's
  # header names self, commentary, user or a tool, and a message to a tool is
  # one call of that tool as the chat template writes it. The names of the
  # arguments and their values are free, and so are messages to the others.
  # A message may also end inside a name or a value. That call cannot be read:
  # closing it here would make a call of an argument that was cut short.
  #
  # A state is asked for the state after a token: a String, the token's text,
  # or a Symbol, its name if it is special. It answers nil if the token cannot
  # come next. States never change.
  module MuseCallFormat
    START, MESSAGE, EOM, EOT = %i[<|start|> <|message|> <|eom|> <|eot|>]

    # The state after the prompt, which ends with "<|start|>assistant".
    # tools: names as a header writes them => as a call does.
    def self.start(tools)
      recipients = {''=>:open, ' to=self'=>:open, ' to=commentary'=>:open, ' to=user'=>:open}
      tools.each { |header, name| recipients[" to=#{header}".b] ||= name }
      between = Between.new(nil)
      open = Open.new(between)
      bodies = recipients.transform_values { |name| name == :open ? open : call(name, between) }
      between.header = Header.new(bodies.transform_keys { |text| "assistant#{text}".b }, ''.b)
      Header.new(bodies, ''.b)
    end

    def self.call(name, between)
      ending = Text.new({'</atem:function_calls>'=>Ended.new(between)})
      parts = {'</atem:invoke>'=>ending}
      parameters = Text.new(parts)
      value = Free.new('</atem:parameter>', parameters, between)
      parts['<atem:parameter name="'] = Free.new('"', Text.new({'>'=>value}, spaces: false), between)
      Text.new({'<atem:function_calls>'=>Text.new({"<atem:invoke name=\"#{name}\">".b=>parameters})})
    end
    private_class_method :call

    # The nonempty beginnings of what remains of the texts after seen.
    def self.beginnings(texts, seen)
      texts.select { |t| t.start_with?(seen) }.flat_map { |t| (seen.size+1..t.size).map { |n| t[seen.size...n] } }.uniq
    end

    # A message's header up to <|message|>: one of the texts that lead to bodies.
    class Header
      def initialize(bodies, seen) = (@bodies, @seen = bodies, seen)

      def after(token)
        return (@bodies[@seen] if token == MESSAGE) if token.is_a?(Symbol)
        seen = @seen+token
        Header.new(@bodies, seen) if @bodies.any? { |text, _| text.start_with?(seen) }
      end

      # The tokens to draw from after one was refused. One that goes on past
      # the text due may be missing.
      def expected = MuseCallFormat.beginnings(@bodies.keys, @seen) + (@bodies.key?(@seen) ? [MESSAGE] : [])
    end

    # A message to self, commentary or the user.
    class Open
      def initialize(between) = @between = between
      def expected = []

      def after(token)
        case token
        when EOM then @between
        when START then @between.after(START)
        else self
        end
      end
    end

    # After <|eom|>: another message, or the end of the turn.
    class Between
      attr_writer :header
      def initialize(header) = @header = header
      def expected = [START, EOT]

      def after(token)
        case token
        when START then @header
        when EOT, '' then self
        end
      end
    end

    # After a call.
    class Ended
      def initialize(between) = @between = between
      def expected = [EOM, EOT]

      def after(token)
        case token
        when EOM then @between
        when EOT, /\A\s*\z/n then self
        end
      end
    end

    # One of the texts that lead to nexts, none of which begins another, with
    # white space before it or not.
    class Text
      def initialize(nexts, seen = ''.b, spaces: true) = (@nexts, @seen, @spaces = nexts, seen, spaces)

      def after(token)
        return if token.is_a?(Symbol)
        token = token.sub(/\A\s+/n, '') if @spaces && @seen.empty?
        return self if token.empty?
        seen = @seen+token
        text, state = @nexts.find { |t, _| seen.start_with?(t) }
        return state.after(seen[text.size..]) if text
        Text.new(@nexts, seen, spaces: @spaces) if @nexts.any? { |t, _| t.start_with?(seen) }
      end

      def expected = MuseCallFormat.beginnings(@nexts.keys, @seen) + (@spaces && @seen.empty? ? ["\n"] : [])
    end

    # Any text up to the closing one, or to the end of the message.
    class Free
      def initialize(closing, state, between, tail = ''.b) = (@closing, @state, @between, @tail = closing, state, between, tail)

      def after(token)
        case token
        when EOM then return @between
        when START then return @between.after(START)
        when Symbol then return self
        end
        text = @tail+token
        at = text.index(@closing)
        return @state.after(text[at+@closing.size..]) if at
        Free.new(@closing, @state, @between, text[-[text.size, @closing.size-1].min..])
      end

      # Only a token that closes the text and goes on wrongly is refused.
      def expected
        seen = (0..@tail.size).map { |at| @tail[at..] }.find { |t| @closing.start_with?(t) }
        MuseCallFormat.beginnings([@closing], seen)
      end
    end
  end
end
