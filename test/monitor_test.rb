require 'minitest/autorun'
require 'fileutils'
require 'tmpdir'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/compute'

class MonitorTest < Minitest::Test
  ADDRESS = '0000:03:00.0'

  def monitor?(outputs)
    Dir.mktmpdir do |dir|
      outputs.each do |name, status|
        FileUtils.mkdir_p(output = File.join(dir, ADDRESS, 'drm/card1', name))
        File.write(File.join(output, 'status'), "#{status}\n")
      end
      Citri::Engine::MuseGlimmer15::RX7900XTX::Compute.monitor?(ADDRESS, dir)
    end
  end

  def test_monitor
    none = {'card1-DP-1' => 'disconnected', 'card1-HDMI-A-1' => 'disconnected', 'card1-Writeback-1' => 'unknown'}
    assert_equal false, monitor?(none)
    assert_equal true, monitor?(none.merge('card1-DP-2' => 'connected'))
    assert_equal true, monitor?(none.merge('card1-VGA-1' => 'unknown'))
    # No outputs, or no address to look at.
    assert_nil monitor?({})
    assert_nil Citri::Engine::MuseGlimmer15::RX7900XTX::Compute.monitor?(nil)
  end
end
