require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_chat'

class MuseCallFormatTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  TOOLS = %w[read read_file write shell a.b].map { |name| {'type'=>'function', 'function'=>{'name'=>name}} }
  CALL = "<atem:function_calls>\n<atem:invoke name=\"%s\">\n<atem:parameter name=\"command\">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"

  def chat(tools = TOOLS, choice = 'auto') = M::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], tools, choice, {'reasoning_effort'=>'low'})

  # The marks of a text as Symbols and the rest in pieces of size bytes.
  def tokens(text, size)
    text.b.split(/(<\|(?:start|message|eom|eot|other)\|>)/).reject(&:empty?).flat_map do |part|
      part.start_with?('<|') ? [part.to_sym] : part.b.scan(/.{1,#{size}}/mn)
    end
  end

  # The state after the text, or what was refused and the text before it.
  def read(text, size = 1, state: chat.call_format)
    before = ''.b
    tokens(text, size).each do |token|
      return [token, before] unless (state = state.after(token))
      before << token.to_s
    end
    state
  end

  def refused(text, size = 1) = read(text, size).then { |r| r.is_a?(Array) ? r.first : nil }

  def test_replies_as_the_template_writes_them
    ["<|message|>Hi<|eot|>", " to=user<|message|>Use <atem:invoke name=\"x\"> <|eot|>",
     " to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>I'll look.<|eom|>" \
     "<|start|>assistant to=read<|message|>#{CALL % 'read'}<|eom|><|start|>assistant to=read_file<|message|>#{CALL % 'read_file'}\n<|eot|>",
     " to=a.b<|message|>\n #{CALL.sub("\n", '').sub('>ls', ">a\n\"b\" </atem:param <|x|> \xC3") % 'a.b'}<|eot|>",
     " to=shell<|message|><atem:function_calls><atem:invoke name=\"shell\"></atem:invoke></atem:function_calls><|eom|><|eot|>"].each do |text|
      [1, 2, 3, 7, 1000].each { |size| assert_nil refused(text, size), "#{text} by #{size}" }
    end
  end

  # What a call holds, parse_call reads.
  def test_accepted_calls_can_be_read
    call = CALL.sub('>ls', ">echo '<b>' && x\n")
    assert_nil refused(" to=shell<|message|>#{call % 'shell'}<|eom|>")
    assert_equal({'command'=>"echo '<b>' && x\n"}, JSON.parse(chat.parse_call(call % 'shell', 'shell').dig(:function, :arguments)))
  end

  # The calls that matthewlenz reported in #16, and others in their way.
  def test_slips_are_refused_where_they_happen
    {" to=write.write<|message|>"=>'.', " to=shell.shell<|message|>"=>'.', " to=functions"=>'f', " to=rea<|message|>"=>:'<|message|>',
     " to=shell<|message|>#{CALL % 'shell.shell'}"=>'.', " to=shell<|message|>#{CALL % 'read'}"=>'r',
     " to=shell<|message|><atem:function_calls>\n<atem:invoke name=\"shell<|message|>"=>:'<|message|>',
     " to=shell<|message|>ls"=>'l', " to=shell<|message|><atem:function_calls>\n<atem:parameter"=>'p',
     " to=shell<|message|>#{(CALL % 'shell').sub("\n</atem:function_calls>", "\n<atem:invoke")}"=>'a',
     " to=shell<|message|>#{CALL % 'shell'} Done"=>'D', " to=self<|message|>x<|eom|>y"=>'y', " to=self<|message|>x<|eom|><|start|>user"=>'u'}.each do |text, at|
      assert_equal at, refused(text), text
    end
  end

  # A name or a value may be cut short; the call is then text, as parse_call has it.
  def test_a_message_may_end_in_an_argument
    call = CALL % 'shell'
    [call[0, call.index('command')+3], call[0, call.index('>ls')+2], call.sub('</atem:parameter>', '')].each do |cut|
      assert_nil refused(" to=shell<|message|>#{cut}<|eom|><|start|>assistant to=user<|message|>Hi<|eot|>"), cut
      assert_nil refused(" to=shell<|message|>#{cut}<|eot|>"), cut
      assert_nil chat.parse_call(cut, 'shell')
    end
    # Once closed, a value cannot go on; what remains of its tag is due.
    open = " to=shell<|message|>#{call[/.*>ls/m]}"
    assert_equal 'x', refused("#{open}</atem:parameter>x")
    assert_equal ['p', 'pa'], read("#{open}</atem:").expected.first(2)
  end

  # Every token expected may come next, and a reply can always go on.
  def test_expected_tokens
    text = " to=read<|message|>#{CALL % 'read'}<|eom|><|start|>assistant to=self<|message|>x<|eot|>"
    all = tokens(text, 1)
    all.size.times do |n|
      state = all.first(n).reduce(chat.call_format) { |s, token| s.after(token) }
      state.expected.each { |token| assert state.after(token), "#{all.first(n).join} #{token}" }
      assert_includes state.expected, all[n] unless state.expected.empty? || state.is_a?(M::MuseCallFormat::Free)
    end
    assert_equal ['_', '_f', '_fi', '_fil', '_file', :'<|message|>'], read(' to=read').expected
    assert_equal ["\n"], read(" to=read<|message|>").expected.grep(/\s/)
  end

  def test_only_requests_with_tools_have_one
    assert_nil chat([]).call_format
    assert_nil chat(TOOLS, 'none').call_format
    # A call writes the name with its quotes escaped.
    quoted = chat([{'type'=>'function', 'function'=>{'name'=>'a"b'}}]).call_format
    refute_kind_of Array, read(" to=a\"b<|message|>#{CALL % 'a&quot;b'}<|eot|>", state: quoted)
  end
end
