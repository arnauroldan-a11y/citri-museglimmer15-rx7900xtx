require 'minitest/autorun'
require 'citri/engine/museglimmer15/rx7900xtx/muse_prompt_cache'

class ImageCloseTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX

  class FakeImages
    attr_reader :closed
    def initialize; @open, @closed = true, 0; end
    def gpu_open? = @open
    def idle = 1.0
    def close_gpu
      @closed += 1
      @open = false
      true
    end
  end

  class FakeGPU
    def if_idle(&block) = block.call
  end

  def test_the_closer_gives_the_encoder_up_when_idle
    cache = M::MusePromptCache.allocate
    images = FakeImages.new
    cache.instance_variable_set(:@images, images)
    cache.instance_variable_set(:@gpu, FakeGPU.new)
    cache.instance_variable_set(:@released, false)
    old = M::MusePromptCache.const_get(:IMAGES_IDLE)
    M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    M::MusePromptCache.const_set(:IMAGES_IDLE, 0.01)
    cache.send(:close_images_later)
    closer = cache.instance_variable_get(:@image_closer)
    closer.join
    assert_equal 1, images.closed
    refute closer.alive?
  ensure
    if M::MusePromptCache.const_defined?(:IMAGES_IDLE, false)
      M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    end
    M::MusePromptCache.const_set(:IMAGES_IDLE, old) if old
  end
end
