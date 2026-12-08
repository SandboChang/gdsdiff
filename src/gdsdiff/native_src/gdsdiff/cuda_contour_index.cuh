#pragma once

// Included in the clipping namespace after OutPt and ContourBounds.
__device__ inline int RayEdge(const IntPoint&, const IntPoint&, const IntPoint&);

// A replay-only sequence index for closed contours. Splices maintain the
// same directed rings as the Clipper links. Subtrees can reject a ray
// query, but each surviving edge uses the original predicate.
class ContourIndex {
    struct Node {
        OutPt* point;
        OutRec* owner;
        ContourBounds box;
        unsigned child[2], parent, first, last;
    };
    Node* entries_ = nullptr;
    unsigned used_ = 0, capacity_ = 0;
    bool stale_ = false;

    __device__ void pull(unsigned id) {
        auto& n = entries_[id];
        const auto p = n.point->Pt;
        n.first = n.last = id;
        n.box = {p.X,p.Y,p.X,p.Y};
        for (unsigned side = 0; side < 2; ++side) if (n.child[side]) {
            const auto& c = entries_[n.child[side]];
            n.box.x0 = min(n.box.x0,c.box.x0);
            n.box.y0 = min(n.box.y0,c.box.y0);
            n.box.x1 = max(n.box.x1,c.box.x1);
            n.box.y1 = max(n.box.y1,c.box.y1);
            if (side) n.last = c.last;
            else n.first = c.first;
        }
    }

    __device__ unsigned root(unsigned id) const {
        while (entries_[id].parent) id = entries_[id].parent;
        return id;
    }

    __device__ void rotate(unsigned id) {
        auto& n = entries_[id];
        auto& p = entries_[n.parent];
        const auto parent = n.parent, grand = p.parent;
        const unsigned side = p.child[1] == id;
        p.child[side] = n.child[!side];
        if (p.child[side]) entries_[p.child[side]].parent = parent;
        n.child[!side] = parent;
        p.parent = id;
        n.parent = grand;
        if (grand) entries_[grand].child[entries_[grand].child[1] == parent] = id;
        pull(parent);
        pull(id);
    }

    __device__ __noinline__ void splay(unsigned id) {
        const auto leader = root(id);
        if (leader == id) return;
        auto* owner = entries_[leader].owner;
        entries_[leader].owner = nullptr;
        while (const auto parent = entries_[id].parent) {
            if (const auto grand = entries_[parent].parent) {
                if ((entries_[grand].child[1] == parent) == (entries_[parent].child[1] == id)) rotate(parent);
                else rotate(id);
            }
            rotate(id);
        }
        entries_[id].owner = owner;
    }

    __device__ unsigned add(OutPt* p) {
        if (used_ == capacity_) { stale_ = true; return 0; }
        const auto id = ++used_;
        ::new (entries_ + id) Node{p,nullptr,{}, {0,0},0,id,id};
        p->ReplayNode = id;
        pull(id);
        return id;
    }

    __device__ unsigned detach_right(unsigned id) {
        auto& n = entries_[id];
        const auto right = n.child[1];
        if (right) entries_[right].parent = 0;
        n.child[1] = 0;
        pull(id);
        return right;
    }

    __device__ unsigned concat(unsigned first, unsigned second) {
        if (!first) return second;
        if (!second) return first;
        first = entries_[first].last;
        splay(first);
        entries_[first].child[1] = second;
        entries_[second].parent = first;
        pull(first);
        return first;
    }

    __device__ unsigned open_after(unsigned id) {
        splay(id);
        entries_[id].owner = nullptr;
        return concat(detach_right(id),id);
    }

    __device__ unsigned build(unsigned first, unsigned stop) {
        struct Range { unsigned lo, hi; };
        Range levels[32]{{first,stop}};
        unsigned depth = 0;
        for (;;) {
            const auto [lo,hi] = levels[depth];
            const auto id = lo + (hi - lo) / 2;
            auto& n = entries_[id];
            if (lo < id && !n.child[0]) {
                n.child[0] = lo + (id - lo) / 2;
                entries_[n.child[0]].parent = id;
                levels[++depth] = {lo,id};
            } else if (id + 1 < hi && !n.child[1]) {
                n.child[1] = id + 1 + (hi - id - 1) / 2;
                entries_[n.child[1]].parent = id;
                levels[++depth] = {id + 1,hi};
            } else {
                pull(id);
                if (!depth) return id;
                --depth;
            }
        }
    }

public:
    static constexpr unsigned min_points = 4096, min_joins = 512;
    static size_t bytes(std::uint64_t points) {
        const auto n = (points <= INT_MAX ? points : INT_MAX) + 1;
        return (n * sizeof(Node) + 15) & ~size_t(15);
    }

    __device__ bool active() const { return entries_ && !stale_; }
    __device__ bool stale() const { return stale_; }
    __device__ void invalidate() { stale_ = entries_ != nullptr; }
    __device__ void disable() { entries_ = nullptr; stale_ = false; }

    __device__ __noinline__ void prepare(unsigned char* memory, size_t bytes, const PolyOutList& records, size_t joins) {
        if (!memory || bytes < min_points * sizeof(Node) || joins < min_joins) return;
        static_assert(alignof(Node) <= 16);
        capacity_ = unsigned(min(bytes / sizeof(Node) - 1, size_t(INT_MAX)));
        used_ = 0;
        entries_ = reinterpret_cast<Node*>(memory);
        for (auto* r : records) if (auto* p = r->Pts) {
            const auto first = used_ + 1;
            do {
                if (p->ReplayNode || !add(p)) { disable(); return; }
                p = p->Next;
            } while (p != r->Pts);
            entries_[build(first,used_ + 1)].owner = r;
        }
        if (used_ < min_points) disable();
    }

    __device__ OutRec* owner(const OutPt* p) const { return entries_[root(p->ReplayNode)].owner; }

    __device__ bool bind(OutRec* r) {
        const auto id = r->Pts->ReplayNode;
        splay(id);
        auto& n = entries_[id];
        auto* a = entries_[n.first].point;
        auto* b = entries_[n.last].point;
        if ((n.owner && n.owner != r) || b->Next != a || a->Prev != b) { invalidate(); return false; }
        n.owner = r;
        return true;
    }

    __device__ __noinline__ void insert_after(const OutPt* after, OutPt* p) {
        if (!active()) return;
        const auto node = add(p);
        if (!node) return;
        const auto id = after->ReplayNode;
        splay(id);
        auto& n = entries_[id];
        auto& insert = entries_[node];
        insert.parent = id;
        insert.child[1] = n.child[1];
        if (n.child[1]) entries_[n.child[1]].parent = node;
        n.child[1] = node;
        pull(node);
        pull(id);
    }

    __device__ void point_changed(const OutPt* p) {
        if (!active()) return;
        const auto id = p->ReplayNode;
        pull(id);
        splay(id);
    }

    __device__ __noinline__ void swap_next(const OutPt* a, const OutPt* next_a, const OutPt* b, const OutPt* next_b) {
        if (!active()) return;
        const auto x = a->ReplayNode, y = b->ReplayNode;
        if (x == y || a->Next != next_b || b->Next != next_a) { invalidate(); return; }
        const auto first = open_after(x);
        if (root(y) == first) {
            splay(y);
            if (!detach_right(y)) invalidate();
        } else concat(first,open_after(y));
    }

    __device__ void reverse_node(const OutPt* p) {
        if (!active()) return;
        auto& n = entries_[p->ReplayNode];
        swap(n.child[0],n.child[1]);
        swap(n.first,n.last);
    }

    __device__ ContourBounds bounds(const OutPt* p) const { return entries_[root(p->ReplayNode)].box; }

    __device__ __noinline__ int locate(const IntPoint& p, const OutPt* ring) const {
        const auto id = root(ring->ReplayNode);
        const auto edge = [&](unsigned a,unsigned b) { return RayEdge(p,entries_[a].point->Pt,entries_[b].point->Pt); };
        int value = edge(entries_[id].last,entries_[id].first);
        if (value < 0) return -1;
        unsigned from = 0, at = id;
        while (at) {
            const auto& n = entries_[at];
            auto next = n.parent;
            if (from == n.parent) {
                if (n.box.y0 <= p.Y && p.Y <= n.box.y1 && p.X <= n.box.x1) {
                    if (n.child[0]) {
                        const auto v = edge(entries_[n.child[0]].last,at);
                        if (v < 0) return -1;
                        value ^= v;
                    }
                    if (n.child[1]) {
                        const auto v = edge(at,entries_[n.child[1]].first);
                        if (v < 0) return -1;
                        value ^= v;
                    }
                    if (n.child[0]) next = n.child[0];
                    else if (n.child[1]) next = n.child[1];
                }
            } else if (from == n.child[0] && n.child[1]) next = n.child[1];
            from = at;
            at = next;
        }
        return value;
    }
};
