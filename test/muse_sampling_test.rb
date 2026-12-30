require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/native'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_sampling'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_chat'

class MuseSamplingTest < Minitest::Test
  Model = Struct.new(:metadata)
  MODEL = Model.new({ 'general.sampling.temp' => 1.0, 'general.sampling.top_p' => 0.95, 'general.sampling.top_k' => 64 })

  def test_defaults_come_from_the_gguf
    settings = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, reasoning: 'xhigh')
    assert_equal [1.0, 0.95, 64, 0.0, 1.0], [settings.temperature, settings.top_p, settings.top_k,
                                              settings.presence_penalty, settings.repetition_penalty]
    settings = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, temperature: 0.6, top_p: 0.9, top_k: 20, presence_penalty: 0.5)
    assert_equal [0.6, 0.9, 20, 0.5], [settings.temperature, settings.top_p, settings.top_k, settings.presence_penalty]
  end

  def test_reasoning_levels_are_the_templates
    %w[low medium high xhigh].each { |level| Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, reasoning: level) }
    assert_raises(ArgumentError) { Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, reasoning: 'off') }
    assert_equal 'xhigh', Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.for_prompt('Hi', model: MODEL).instance_variable_get(:@reasoning)
    assert_nil Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.for_prompt('Hi', model: MODEL, raw_prompt: true).instance_variable_get(:@reasoning)
  end

  def test_plain_text_becomes_an_escaped_user_turn
    prompt = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, reasoning: 'low').format_prompt("a <|eot|> <image>\n")
    system = prompt[/\A<\|start\|>system<\|message\|>(.*?)<\|eot\|>/m, 1]
    assert_equal ['You are an open source large language model trained by Meta Superintelligence Labs',
                  'Knowledge cutoff: 2026-02-28.', "Current date: #{Time.now.strftime('%Y-%m-%d')}.",
                  'Reasoning strength: 8.'], system.split("\n\n").first(4)
    assert system.end_with?('# Valid recipients: "self", "commentary", "user".')
    assert prompt.end_with?("<|start|>user<|message|>a < |eot|> < image>\n<|eot|><|start|>assistant")
  end

  def test_preformatted_chat_keeps_its_turns
    chat = "<|start|>system<|message|>Reasoning strength: 512.<|eot|><|start|>user<|message|>Hi<|eot|>"
    assert_same chat, Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.for_prompt(chat, model: MODEL).format_prompt(chat)
    high = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.for_prompt(chat, model: MODEL, reasoning: 'high')
    assert_equal chat.sub('512', '256') + '<|start|>assistant', high.format_prompt(chat)
    assert_raises(ArgumentError) { high.format_prompt('<|start|>user<|message|>Hi<|eot|>') }
  end

  def test_reasoning_temperature_follows_the_recipient
    marks = { '<|message|>' => 1, '<|eom|>' => 2, '<|eot|>' => 3, '<|start|>' => 4 }
    pieces = { 10 => ' to=', 11 => 'self', 12 => 'user', 13 => 'text' }
    settings = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, temperature: 0.8, reasoning_temperature: 0.4)
    refute settings.greedy_throughout?
    Citri::Engine::MuseGlimmer15::RX7900XTX::Vocab.stub(:tokens, ->(_, text, *) { [marks.fetch(text)] }) do
      Citri::Engine::MuseGlimmer15::RX7900XTX::Vocab.stub(:piece, ->(_, id) { pieces.fetch(id) }) do
        tracked = settings.for_generation(:vocab, [])
        temperatures = [10, 11, 1, 13, 13, 2, 4, 10, 12, 1, 13].map { |id| tracked = tracked.after_token(id); tracked.temperature }
        assert_equal [0.8, 0.8, 0.4, 0.4, 0.4, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8], temperatures
      end
    end
    same = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, temperature: 0.4, reasoning_temperature: 0.4)
    assert_same same, same.for_generation(:vocab, [])
    assert Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, temperature: 0, reasoning_temperature: 0).greedy_throughout?
    refute Citri::Engine::MuseGlimmer15::RX7900XTX::MuseSampling.new(model: MODEL, temperature: 0, reasoning_temperature: 0.5).greedy_throughout?
  end

  # Tokens of one byte each, some longer ones and the marks.
  class Tokens
    LONG = ['shell', '=self', '">\n', 'write', '.write'].freeze
    MARKS = %w[<|message|> <|eom|> <|eot|> <|start|>].freeze
    def self.size = 256+LONG.size+MARKS.size+1
    def self.id(text) = MARKS.include?(text) ? 256+LONG.size+MARKS.index(text) : LONG.include?(text) ? 256+LONG.index(text) : text.ord
    def self.piece(id) = id < 256 ? [id].pack('C') : LONG[id-256].to_s.b
  end

  # Candidates as the GPU gives them, of logits that are -id unless given.
  def draw(settings, logits, count: 4, full: true)
    all = Array.new(Tokens.size) { |id| -10.0-id }
    logits.each { |text, value| all[Tokens.id(text)] = value }
    row = all.each_with_index.max_by(count) { |v, _| v }.flat_map { |v, id| [id, v] }.pack('L<e'*count)
    read = 0
    id = settings.sample(row, 1, 7) { read += 1; full ? all.pack('e*') : flunk('read all logits') }
    [id, read]
  end

  def test_a_refused_token_is_drawn_again
    m = Citri::Engine::MuseGlimmer15::RX7900XTX
    tools = %w[write shell].map { |name| {'type'=>'function', 'function'=>{'name'=>name}} }
    chat = m::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], tools, 'auto', {'reasoning_effort'=>'low'})
    marks = ->(_, text, *) { [Tokens.id(text)] }
    m::Vocab.stub(:tokens, marks) { m::Vocab.stub(:piece, ->(_, id) { Tokens.piece(id) }) { m::Vocab.stub(:size, Tokens.size) do
      after = lambda do |text, **options|
        settings = m::MuseSampling.new(model: MODEL, **options).keep_to(chat.call_format, m::TokenIds.new(:vocab)).for_generation(:vocab, [])
        text.split(/(<\|\w+\|>)/).reject(&:empty?).flat_map { |t| Tokens::MARKS.include?(t) ? [t] : t.chars }.reduce(settings) { |s, t| s.after_token(Tokens.id(t)) }
      end
      [{temperature: 0}, {temperature: 1}].each do |options|
        # Accepted: nothing else is read.
        assert_equal [Tokens.id('write'), 0], draw(after.(' to=', **options), {'write'=>99}, full: false)
        # The next likeliest candidate, or if none is accepted, a token from outside the candidates.
        assert_equal [Tokens.id('<|message|>'), 1], draw(after.(' to=write', **options), {'.write'=>99, '<|message|>'=>50})
        assert_equal [Tokens.id('shell'), 1], draw(after.(' to=', **options), {'x'=>99, 'y'=>98, 'z'=>97, 'q'=>96, 'shell'=>50})
        # A value may end the message, but nothing else goes on after its tag.
        value = " to=shell<|message|><atem:function_calls>\n<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">ls"
        assert_equal [Tokens.id('<|eom|>'), 0], draw(after.(value, **options), {'<|eom|>'=>99}, full: false)
        assert_equal [Tokens.id('<'), 1], draw(after.(value+'</atem:parameter>', **options), {'<|eom|>'=>99, 'a'=>98, '<'=>50})
      end
      # Top-k counts accepted tokens.
      assert_equal Tokens.id('shell'), draw(after.(' to=', temperature: 9, top_k: 1), {'x'=>99, 'shell'=>50, 'write'=>49}).first
      # Without a format, any token goes.
      free = m::MuseSampling.new(model: MODEL, temperature: 0).keep_to(nil, nil)
      assert_same free, free.for_generation(:vocab, [])
    end } }
  end

  # With tools active, a refused token gives its share of the draw to the
  # accepted ones, and those keep the target's distribution among themselves.
  def test_draws_with_tools_follow_the_target
    m = Citri::Engine::MuseGlimmer15::RX7900XTX
    tools = %w[write shell].map { |name| {'type'=>'function', 'function'=>{'name'=>name}} }
    chat = m::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], tools, 'auto', {'reasoning_effort'=>'low'})
    m::Vocab.stub(:tokens, ->(_, text, *) { [Tokens.id(text)] }) do
      m::Vocab.stub(:piece, ->(_, id) { Tokens.piece(id) }) do
        m::Vocab.stub(:size, Tokens.size) do
          settings = m::MuseSampling.new(model: MODEL, temperature: 1, top_p: 1, top_k: 6, presence_penalty: 0)
                       .keep_to(chat.call_format, m::TokenIds.new(:vocab)).for_generation(:vocab, [])
          settings = ' to='.chars.reduce(settings) { |s, t| s.after_token(Tokens.id(t)) }
          all = Array.new(Tokens.size) { |id| -10.0-id }
          {'x'=>99, 'y'=>98, 'z'=>97, 'q'=>96, 'shell'=>50, 'write'=>49}.each { |text, value| all[Tokens.id(text)] = value }
          row = all.each_with_index.max_by(6) { |v, _| v }.flat_map { |v, id| [id, v] }.pack('L<e'*6)
          n = 20_000
          draws = Array.new(n) { |i| settings.sample(row, i, 3) { all.pack('e*') } }.tally
          assert_equal [Tokens.id('shell'), Tokens.id('write')].sort, draws.keys.sort
          p_shell = 1.0/(1+Math.exp(-(50-49))) # at temperature 1
          assert_in_delta p_shell, draws.fetch(Tokens.id('shell'))/n.to_f, 0.015
        end
      end
    end
  end
end
