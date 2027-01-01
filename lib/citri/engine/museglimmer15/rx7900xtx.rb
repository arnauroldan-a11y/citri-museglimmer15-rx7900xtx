require_relative 'rx7900xtx/base'
require_relative 'rx7900xtx/core'
require_relative 'rx7900xtx/models'
require_relative 'rx7900xtx/images'
require_relative 'rx7900xtx/muse_chat'
require_relative 'rx7900xtx/muse_prompt_cache'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::DEFAULT} or unsloth:UD-QUANT (#{Models::UNSLOTH_QUANTS.join(', ')}), downloaded from the Hugging Face Hub, or a local GGUF (default #{Models::DEFAULT})",
      '--disable-recode' => 'Run a main model whose Q4_K matrices cannot be recoded for the faster kernels (default: the preset\'s)',
      '--context-size N' => 'Context capacity in tokens (default 262144, or less to fit in GPU memory)',
      '--gpu INDEX' => 'Vulkan GPU index (default: an RX 7900 XTX, else another RDNA3 Radeon)',
      '--enable-graphics-queue' => 'Run on the graphics queue: about 2% faster, but a desktop on the same GPU stutters',
      '--disable-graphics-queue' => 'Run on a compute queue (default: if a monitor is connected to the GPU)',
      '--draft FILE' => 'Use this DFlash drafter GGUF (default: the preset\'s)',
      '--disable-draft' => 'Decode without a drafter',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (default: the preset\'s)',
      '--disable-vision' => 'Accept no images',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Reasoning strength: #{MuseSampling::EFFORTS.join(', ')} (default #{MuseSampling::DEFAULT_EFFORT})",
      '--chat-template-kwargs JSON' => 'Variables of the chat template, which requests can override, e.g. \'{"current_date":""}\' for no date',
      '--temperature N' => 'Sampling temperature (default from the GGUF, 1.0; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature of messages to self (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default from the GGUF, 0.95)',
      '--top-k K' => 'Candidate count from 1 to 64 (default from the GGUF, 64)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--enable-tolerant-tool-calls' => 'Deprecated, has no effect: function calls are kept to a form that can be read',
      '--parallel N' => 'Requests that take turns; more wait (default 1)',
      '--gpu-sessions N' => 'Sessions kept in GPU memory (default: as many as fit beside the image encoder)',
      '--cache-sessions N' => 'Deprecated, has no effect: --cache-size alone limits the prompt cache',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)',
      '--cache-spacing N' => 'Deprecated, has no effect: checkpoints are where requests and responses end'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens, :parallel

  # Options arrive as strings from the command line; Ruby callers may pass
  # numbers and symbols.
  # share_drafter: true makes the drafter share GPU memory with prefill even
  # when everything fits (for tests).
  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, draft: nil, vision: nil, mmproj: nil, model_id: nil, max_output_tokens: nil, seed: nil,
                 reasoning: MuseSampling::DEFAULT_EFFORT, chat_template_kwargs: {}, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                 min_p: nil, presence_penalty: nil, repetition_penalty: nil, parallel: 1, gpu_sessions: nil, cache_sessions: nil, cache_storage: :ram, cache_size: 4096,
                 cache_spacing: nil, tolerant_tool_calls: nil, recode: nil, graphics_queue: nil, share_drafter: false)
    explicit = !context_size.nil?
    @context_size = integer('context-size', context_size) if explicit
    raise ArgumentError, 'draft must be a file, enabled or disabled' unless [nil, true, false].include?(draft) || draft.is_a?(String)
    raise ArgumentError, 'vision must be enabled or disabled' unless [nil, true, false].include?(vision)
    raise ArgumentError, 'recode must be enabled or disabled' unless [nil, true, false].include?(recode)
    raise ArgumentError, 'graphics-queue must be enabled or disabled' unless [nil, true, false].include?(graphics_queue)
    model, draft, mmproj, recode = Models.resolve(model, draft, vision, mmproj, recode)
    gpu_index = integer('gpu', gpu) if gpu
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    raise ArgumentError, 'draft file not found' if draft && !File.file?(draft)
    raise ArgumentError, 'mmproj file not found' if mmproj && !File.file?(mmproj)
    unless MuseSampling::EFFORTS.include?(reasoning)
      raise ArgumentError, "Muse Glimmer reasoning must be one of #{MuseSampling::EFFORTS.join(', ')}"
    end
    @template_kwargs = {'reasoning_effort' => reasoning}.merge(template_kwargs(chat_template_kwargs))
    MuseChat.template_kwargs(@template_kwargs) # Refuses bad values before the model loads.
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    @parallel = integer('parallel', parallel)
    raise ArgumentError, 'parallel must be positive' unless @parallel.positive?
    gpu_sessions = integer('gpu-sessions', gpu_sessions) if gpu_sessions
    raise ArgumentError, 'gpu-sessions must be positive' if gpu_sessions && !gpu_sessions.positive?
    warn 'warning: --cache-sessions is deprecated and has no effect; --cache-size limits the prompt cache' if cache_sessions
    warn 'warning: --cache-spacing is deprecated and has no effect; checkpoints are where requests and responses end' if cache_spacing
    warn 'warning: --enable-tolerant-tool-calls is deprecated and has no effect; function calls are kept to a form that can be read' if tolerant_tool_calls
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @model = GGUF.new(model, recode: recode)
    raise ArgumentError, 'expected a muse-glimmer checkpoint' unless @model.metadata['general.architecture'] == 'muse-glimmer'
    maximum = @model.metadata.fetch('muse-glimmer.context_length')
    raise ArgumentError, "context size must be between 1 and #{maximum}" if explicit && !@context_size.between?(1, maximum)
    requested = explicit ? @context_size : [DEFAULT_CONTEXT, maximum].min
    @defaults = MuseSampling.new(model: @model, draft: draft, **@sampling_options)
    @model_id = model_id || @model.metadata.fetch('general.name', File.basename(model, '.gguf'))
    @draft = draft
    @vocab = Vocab.open(model)
    @token_ids = TokenIds.new(@vocab)
    specials = Vocab.specials(@vocab)
    @special_sizes = specials.to_h { |id, text, _| [id, text.bytesize] }
    # Longest first, the order in which llama.cpp matches them.
    @specials = Chat.index_specials(specials.sort_by { |_, text, _| -text.bytesize })
    @message_start, @message_body, @message_end, @turn_end = %w[<|start|> <|message|> <|eom|> <|eot|>].map { |s| Vocab.tokens(@vocab, s, true, false).fetch(0) }
    @image_token = Vocab.tokens(@vocab, MuseChat::IMAGE_TOKEN, true, false).fetch(0)
    @images = Images.new(mmproj, @vocab, @model.metadata.fetch('muse-glimmer.embedding_length')) if mmproj
    graphics_queue = graphics_queue?(gpu_index) if graphics_queue.nil?
    build = plan_memory(draft, gpu_index, requested, explicit, share_drafter)
    if build.share && (@parallel > 1 || (gpu_sessions || 1) > 1)
      raise ArgumentError, "#{@parallel > 1 ? '--parallel' : '--gpu-sessions'} above 1 needs a drafter that stays in GPU memory: " \
                           'lower --context-size or pass --disable-draft'
    end
    @context_size = build.capacity
    @cache = MusePromptCache.new(@model, @vocab, @context_size, draft: draft, gpu_index: gpu_index, ram_mib: budget, storage: storage,
                                 images: @images, image_token: @image_token, share_drafter: build.share, build: build,
                                 gpu_sessions: gpu_sessions, graphics_queue: graphics_queue, wrap_drafter: method(:drafter))
    @cache.allocate(@defaults)
    unless gpu_sessions || build.share
      warn "sessions in GPU memory: #{@cache.resident_sessions}, #{@cache.session_bytes / 2**20} MiB each"
    end
    if @images && (room = @cache.room_for_images) < @images.gpu_bytes
      @vision_off = "images are off: the image encoder needs #{@images.gpu_bytes / 2**20} MiB of GPU memory and " \
                    "#{room / 2**20} MiB can be made free"
      warn "warning: #{@vision_off}"
      @cache.disable_images
      @images.close
      @images = nil
    end
  end

  DEFAULT_CONTEXT = 262_144

  # Whether to run on the graphics queue when no option says so: only if no
  # monitor is connected to the GPU, as a desktop would stutter.
  def graphics_queue?(gpu_index)
    case Compute.monitor?(Compute.pci_address(gpu_index))
    when false
      warn 'GPU queue: graphics, as no monitor is connected (--disable-graphics-queue if a desktop on this GPU stutters)'
      return true
    when true
      warn 'GPU queue: compute, as a monitor is connected (--enable-graphics-queue is about 2% faster, but the desktop stutters)'
    else
      warn 'GPU queue: compute, as Linux does not tell whether a monitor is connected'
    end
    false
  end
  private :graphics_queue?

  # The graphs that fit any request (MusePromptCache.plan), with a warning
  # when the drafter shares GPU memory or the context is smaller than asked.
  def plan_memory(draft, gpu_index, requested, explicit, share_drafter)
    draft_model = GGUF.new(draft) if draft
    available = Compute.vram_available(gpu_index)
    build, how = MusePromptCache.plan(@model, draft_model, requested, explicit: explicit, available: available)
    if share_drafter && !build.share
      build = MusePromptCache.build(@model, draft_model, build.capacity, share: true)
      how = :shared
    end
    case how
    when :shared
      warn "warning: the drafter shares GPU memory with prefill to fit a context of #{build.capacity} tokens; " \
           'first tokens come about 0.2 s later'
    when :reduced
      warn "warning: the context is #{build.capacity} tokens, not #{requested}, to fit in GPU memory " \
           "(#{available / 2**20} MiB free)#{'; the drafter shares GPU memory with prefill' if build.share}"
    end
    build
  end
  private :plan_memory

  # The drafter for a reply, given DFlash2's. A subclass can put another around
  # it: see DFlash2::Drafter, and ContextNgram.
  def drafter(dflash2) = dflash2

  # The prompt cache, for the core's session files (POST /slots).
  def prompt_cache = @cache

  def close
    @cache&.close
    @images&.close
    Vocab.close(@vocab) if @vocab
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.metadata['tokenizer.chat_template'],
     chat_template_caps: {reasoning_effort_levels: MuseSampling::EFFORTS},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @template_kwargs['reasoning_effort'], seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  # images: the request's image bytes by index (Images#ids), encoded only
  # if prefill reaches them. text and offset: a chat's rendered prompt, and
  # where its tokens start in it, for the prompt cache.
  Prepared = Struct.new(:ids, :sampling, :conversation, :images, :text, :offset) do
    def prompt_tokens = ids.size
  end

  # --chat-template-kwargs: JSON, or a hash from Ruby callers.
  def template_kwargs(value)
    value = JSON.parse(value) if value.is_a?(String)
    raise ArgumentError, 'chat-template-kwargs must be a JSON object' unless value.is_a?(Hash)
    value.transform_keys(&:to_s)
  rescue JSON::ParserError
    raise ArgumentError, 'chat-template-kwargs must be a JSON object'
  end

  def prepare(request)
    data = request.data
    if request.chat
      # As in llama.cpp, a request's variables replace the command line's one
      # by one, and its reasoning_effort field replaces both.
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      kwargs = @template_kwargs.merge(kwargs)
      kwargs['reasoning_effort'] = data['reasoning_effort'] if data['reasoning_effort']
    end
    sampling = MuseSampling.new(model: @model, draft: @draft, **@sampling_options.merge(request.sampling))
    conversation = MuseChat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), kwargs) if request.chat
    sampling.keep_to(conversation.call_format, @token_ids) if conversation
    text = request.chat ? conversation.prompt : data['prompt']
    raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
    return Prepared.new(Vocab.tokens(@vocab, text), sampling, nil, {}) unless request.chat
    # Only what follows the beginning of an earlier prompt needs tokenizing.
    known, size = request.reuse ? @cache.known_tokens(text) : [[], 0]
    ids = known + Chat.tokens(@vocab, @specials, text, start: size)
    limit = ids.index(@image_token) unless conversation.images.empty?
    ids, images = with_images(ids, conversation.images)
    offset = Chat::Offsets.new(@vocab, @special_sizes, text, ids, known: known.size, size: size, limit: limit)
    Prepared.new(ids, sampling, conversation, images, text, offset)
  end

  # A Muse Glimmer turn is a series of messages, each a header naming its
  # recipient, <|message|>, and a body ending at <|eom|> (or <|eot|>, which
  # ends generation). Messages to self are reasoning, to commentary or the
  # user content, and to a tool (with tools in a chat) function calls. Raw
  # completions stream every token.
  def complete(prepared, request, limit, timings)
    ids, conversation, stops = prepared.ids, prepared.conversation, request.stops
    output = nil
    header = conversation ? +''.b : nil
    call_bytes = nil
    call_recipient = nil
    calls = 0
    text = proc { |field| Output.new(stops) { |s| yield field, s } }
    output = text.call(:content) unless conversation
    finish = lambda do
      if call_bytes
        body = call_bytes.force_encoding('UTF-8').scrub
        if (call = conversation.parse_call(body))
          yield :tool_calls, [call.merge(index: calls)]
          calls += 1
        else
          # A call cut off by the token limit is not the model's mistake.
          if timings.predicted_n < limit
            request.errors.puts "unreadable call to #{call_recipient}, returned as text: #{body.inspect}"
          end
          content = text.call(:content)
          throw :stop, 'stop' unless content.write(body)
          content.finish
        end
        call_bytes = nil
      end
      output&.finish
      output = nil
    end
    reason = with_images_of(prepared) { catch(:stop) do
      # Every chat starts with a system message, which ends at the first <|eot|>:
      # the text of messages has none.
      system_end = ids.index(@turn_end)&.succ if conversation
      @cache.generate(ids, limit, sampling: prepared.sampling, seed: request.seed, reuse: request.reuse, system_end: system_end,
                      text: prepared.text, offset: prepared.offset, timings: timings) do |id|
        timings.record_token
        if conversation && id == @message_body && header
          recipient = header.force_encoding('UTF-8').scrub[/\bto=(\S+)/, 1] || 'user'
          header = nil
          if %w[self commentary user].include?(recipient) || conversation.tools.empty?
            output = text.call(recipient == 'self' ? :reasoning_content : :content)
          else
            call_bytes = +''.b
            call_recipient = recipient
          end
        elsif conversation && (id == @message_end || id == @message_start)
          finish.call
          header = id == @message_start ? +''.b : nil
        elsif header
          header << Vocab.piece(@vocab, id)
        elsif call_bytes
          call_bytes << Vocab.piece(@vocab, id)
        elsif output
          throw :stop, 'stop' unless output.write(Vocab.piece(@vocab, id))
        end
      end
      finish.call
      if timings.predicted_n == limit
        'length'
      elsif calls.positive?
        'tool_calls'
      else
        'stop'
      end
    end }
    reason
  end

  private

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # Each <|patch|> of an image part becomes that image's tokens.
  # Returns the IDs with each image's tokens in place of its marker, and the
  # images' bytes by index. Images are only tokenized here; the prompt cache
  # encodes those that prefill reaches.
  def with_images(ids, images)
    return [ids, {}] if images.empty?
    raise ArgumentError, @vision_off || 'images need a server started with --mmproj' unless @images
    raise ArgumentError, 'image markers do not match the images' unless ids.count(@image_token) == images.size
    pending = {}
    expanded = images.map do |bytes|
      index, tokens = @images.ids(bytes)
      pending[index] = bytes
      tokens
    end
    [ids.flat_map { |id| id == @image_token ? expanded.shift : id }, pending]
  end

  def with_images_of(prepared, &generation)
    return yield unless @images
    @images.with(prepared.images, &generation)
  end
end
