require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  module DFlash2
    # What a round costs in ms, by context length, on the RX 7900 XTX: the
    # drafter's run, the scoring of the block's other eight rows, and the
    # verification of eight or sixteen rows, whose sliding layers read more
    # until their window is full. Computed, not timed, so that the same request
    # makes the same rounds.
    DRAFT_MS = 3.55
    REST_MS = 1.0
    WINDOW = 2048
    def self.verify_ms(position,wide)
      base,full,sliding = wide ? [19.97,53.8e-6,295e-6] : [19.77,25.4e-6,160e-6]
      base+full*position+sliding*[position,WINDOW].min
    end

    # The tokens a millisecond has brought so far in a reply, as if it had
    # begun with three tokens in 20 ms.
    class Pace
      def initialize = (@tokens, @ms = 3.0, 20.0)
      def per_ms = @tokens/@ms
      def add(tokens,ms) = (@tokens += tokens; @ms += ms)
    end

    # Tokens accepted past the seventh when seven in a row are (measured).
    REST_TOKENS = 4.1

    # The drafter is surer than it is right. With odds = p/(1-p), the odds
    # that a candidate is the target's token are scale*odds**power of the
    # drafter's: [scale, power] at the block's first position and at later
    # ones. Fitted to 8,500 rounds of nine prompts at temperatures 0 and 1.
    TRUST = [[0.475,0.695],[0.343,0.642]].freeze

    def self.trusted(chance,depth)
      return 1.0 if chance >= 1.0
      scale,power = TRUST[depth.zero? ? 0 : 1]
      odds = scale*(chance/(1-chance))**power
      odds/(1+odds)
    end

    # The likeliest tree of tokens after the anchor: from the anchor alone,
    # again and again the token with the highest chance among those that
    # follow a token of the tree. A token's chance is the product along its
    # path, given how the target will draw it (Race.tree) unless the most likely
    # one is taken. Seven tokens fill eight rows. Fifteen are taken if the tokens they
    # are expected to add bring more than the extra time does at the pace so
    # far; if the seven are one path, they may also reach into the block's
    # other rows. Returns [ids, parents, the round's ms]; row 0 is the
    # anchor, and parents[i] the row before row i.
    #
    # The target's own draws are followed through the tree, so the tree has no
    # effect on the output's distribution.
    def self.tree(handle,position,anchor,width,sampling,seed,pace)
      raw = handle.lattice(position,anchor)
      temperature = sampling.temperature
      room = width > 8 ? 15 : 7
      known = {}
      likeliest = lambda do |rows|
        temperature.zero? ? grow(rows,room,known) : Race.tree(rows,room,temperature,seed,position+1)
      end
      nodes = likeliest.(raw)
      ids = 7
      ms = DRAFT_MS+verify_ms(position,false)
      if room > 7
        extra = verify_ms(position,true)-verify_ms(position,false)
        branches = nodes.drop(7).sum(&:first)-extra*pace.per_ms
        seven = nodes.first(7)
        deeper = seven.size == 7 && seven.each_with_index.all? { |n,i| n[2] == i } ? seven.last.first*REST_TOKENS-(extra+REST_MS)*pace.per_ms : 0.0
        if deeper > 0 && deeper > branches
          nodes = likeliest.(raw+handle.rest_lattice)
          ids, ms = 15, ms+extra+REST_MS
        elsif branches > 0
          ids, ms = 15, ms+extra
        end
      end
      nodes = nodes.first(ids)
      [nodes.map { |n| n[1] },[nil,*nodes.map { |n| n[2] }],ms]
    end

    # For greedy requests: the tree's first tokens, in the order taken, as
    # [chance, id, parent row]. known: siblings by depth and predecessor, kept
    # between calls.
    def self.grow(raw,count,known)
      depths = raw.bytesize/1088
      # Open choices, the best sibling left of each row: [chance, siblings,
      # rank, parent row, depth, the parent's chance]. siblings: the candidate
      # indices, best first, their logits and the sum of their weights.
      open = []
      follow = lambda do |before,row,depth,predecessor|
        siblings = known[depth*16+predecessor] ||= begin
          logits = raw.byteslice(depth*1088+64*(1+predecessor),64).unpack('e16')
          peak = logits.max
          [(0...16).sort_by { |k| -logits[k] },logits,peak,logits.sum { |v| Math.exp(v-peak) }]
        end
        open << [before*trusted(1/siblings[3],depth),siblings,0,row,depth,before]
      end
      follow.(1.0,0,0,0)
      nodes = []
      while nodes.size < count && (best = open.max_by(&:first))
        chance,siblings,rank,parent,depth,before = best
        order,logits,peak,total = siblings
        k = order[rank]
        nodes << [chance,raw.unpack1('e',offset: depth*1088+4*k).to_i,parent]
        if (other = order[rank+1])
          best[0] = before*trusted(Math.exp(logits[other]-peak)/total,depth)
          best[2] = rank+1
        else
          open.delete_if { |o| o.equal?(best) }
        end
        follow.(chance,nodes.size,depth+1,k) if depth+1 < depths
      end
      nodes
    end
    private_class_method :grow

    # Drafts for one reply. Another drafter can wrap this one (the engine's
    # drafter method) to replace its drafts: it needs these two methods, and
    # calls this one's in the rounds that it leaves to it.
    class Drafter
      def initialize(handle) = (@handle, @pace = handle, Pace.new)

      # What may follow tokens (the conversation so far, not to be changed) and
      # the anchor after them: up to width-1 tokens (the rest is not used), and
      # for each row its parent row, as DFlash2.tree returns them.
      def draft(tokens, anchor, width, sampling, seed, position)
        ids, parents, @ms = DFlash2.tree(@handle, position, anchor, width, sampling, seed, @pace)
        [ids, parents]
      end

      # How many tokens of the last draft the target took.
      def accepted(count) = @pace.add(count+1, @ms)
    end

    # The token after the anchor, drawn from the target, and those after it
    # along the branches: the rows accepted and the token after them. position:
    # the anchor's. The block gives the logits of all tokens in a row, if the
    # sampling needs them.
    def self.follow(ids,parents,rows,sampling,seed,position)
      path = []
      row = 0
      id = sampling.sample(rows[row],seed,position += 1) { yield row }
      while (row = (1..ids.size).find { |r| parents[r] == row && ids[r-1] == id })
        path << row
        sampling = sampling.after_token(id)
        id = sampling.sample(rows[row],seed,position += 1) { yield row }
      end
      [path,id,sampling]
    end
  end
end
