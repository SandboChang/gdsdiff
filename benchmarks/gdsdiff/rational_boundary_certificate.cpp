// Offline, exhaustive certificate. This does not call the CUDA arrangement,
// its contact index, its winding ray or its contour builder.
#include "gds_hierarchical_input.hpp"
#include "gdsdiff/rational_boundary.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <thread>

namespace h = gdsdiff::hierarchical_input;
namespace r = gdsdiff::rational_boundary;
using W = __int128;
using I = std::int64_t;

struct XY { int x,y; bool operator==(XY b) const {return x==b.x&&y==b.y;} };
struct Box { int x0,y0,x1,y1; };
struct Edge { XY a,b; };

static Box box(Edge p) {
    return {std::min(p.a.x,p.b.x),std::min(p.a.y,p.b.y),std::max(p.a.x,p.b.x),std::max(p.a.y,p.b.y)};
}
static Box unite(Box a,Box b) {
    return {std::min(a.x0,b.x0),std::min(a.y0,b.y0),std::max(a.x1,b.x1),std::max(a.y1,b.y1)};
}
static bool meets(Box a,Box b) { return a.x0<=b.x1&&b.x0<=a.x1&&a.y0<=b.y1&&b.y0<=a.y1; }
static I det(I a,I b,I c,I d) { return a*d-b*c; }

// A median-split CPU index, independent of the device's Morton tree.
struct Search {
    struct Node { Box bounds; unsigned first, stop, right; };
    std::vector<Node> nodes;
    std::vector<unsigned> order;
    unsigned build(const std::vector<Box>& boxes,unsigned first,unsigned stop) {
        auto bounds=boxes[order[first]];
        for(unsigned i=first+1;i<stop;++i)bounds=unite(bounds,boxes[order[i]]);
        const auto id=unsigned(nodes.size());
        nodes.push_back({bounds,first,stop,0});
        if(stop-first>8){
            const bool horizontal=bounds.x1-bounds.x0>=bounds.y1-bounds.y0;
            const auto mid=first+(stop-first)/2;
            const auto key=[&](unsigned i){const auto b=boxes[i];return horizontal?b.x0+b.x1:b.y0+b.y1;};
            std::nth_element(order.begin()+first,order.begin()+mid,order.begin()+stop,
                             [&](unsigned a,unsigned b){return key(a)<key(b);});
            build(boxes,first,mid);
            nodes[id].right=build(boxes,mid,stop);
        }
        return id;
    }
    explicit Search(const std::vector<Box>& boxes):order(boxes.size()) {
        std::iota(order.begin(),order.end(),0u);
        if(!boxes.empty())build(boxes,0,boxes.size());
    }
    template<class Visit> void query(Box b,Visit f,unsigned at=0) const {
        if(nodes.empty()||!meets(b,nodes[at].bounds))return;
        const auto& n=nodes[at];
        if(n.right){query(b,f,at+1);query(b,f,n.right);}
        else for(unsigned i=n.first;i<n.stop;++i)f(order[i]);
    }
};

struct Fraction {
    I n,d;
    bool operator<(Fraction b) const { return W(n)*b.d<W(b.n)*d; }
    bool operator==(Fraction b) const {return W(n)*b.d==W(b.n)*d;}
};

static void contact(Edge e,Edge f,std::vector<Fraction>& cuts) {
    const I x=e.b.x-e.a.x,y=e.b.y-e.a.y,u=f.b.x-f.a.x,v=f.b.y-f.a.y,px=f.a.x-e.a.x,py=f.a.y-e.a.y;
    I norm=det(x,y,u,v), at=det(px,py,u,v), other=det(px,py,x,y);
    if(norm<0){norm=-norm;at=-at;other=-other;}
    if(norm){
        if(0<at&&at<norm&&0<=other&&other<=norm)cuts.push_back({at,norm});
    }else if(!other){
        for(auto p:{f.a,f.b}){
            I n=x?p.x-e.a.x:p.y-e.a.y,d=x?x:y;
            if(d<0){d=-d;n=-n;}
            if(0<n&&n<d)cuts.push_back({n,d});
        }
    }
}

struct Query { W x,y; I d; int vx,vy; };
static Query probe(Edge e,Fraction a,Fraction b) {
    const auto scale=a.d+b.d,p=a.n+b.n;
    const auto x=e.b.x-e.a.x,y=e.b.y-e.a.y;
    return {W(e.a.x)*scale+W(x)*p,W(e.a.y)*scale+W(y)*p,scale,-y,x};
}

struct Outline { unsigned from,to,channel; };
struct Scene {
    std::vector<Edge> edges;
    std::vector<Box> edge_boxes, outline_boxes;
    std::vector<Outline> outlines;
    std::vector<std::vector<unsigned>> x_order;
    void add(const std::vector<XY>& points,unsigned channel) {
        if(points.size()<3)return;
        auto b=box({points.back(),points.front()});
        const auto first=unsigned(edges.size());
        for(unsigned i=0,j=points.size()-1;i<points.size();j=i++){
            if(points[j]==points[i])continue;
            const Edge e{points[j],points[i]};
            edges.push_back(e); edge_boxes.push_back(box(e)); b=unite(b,edge_boxes.back());
        }
        const auto end=unsigned(edges.size());
        if(end==first)return;
        outlines.push_back({first,end,channel});outline_boxes.push_back(b);
        x_order.emplace_back();
        if(end-first>48){
            auto& seq=x_order.back();seq.resize(end-first);std::iota(seq.begin(),seq.end(),first);
            std::sort(seq.begin(),seq.end(),[&](unsigned a,unsigned b){return edge_boxes[a].x0<edge_boxes[b].x0;});
        }
    }

    // Use the vertical ray, rather than the arrangement's horizontal ray.
    std::pair<unsigned,unsigned> classify(Query p,const Search& polygons) const {
        const int x=int(p.x/p.d),y=int(p.y/p.d);
        unsigned left=0,right=0;
        polygons.query({x,y,x,y},[&](unsigned index) {
            const auto b=outline_boxes[index];
            if(p.x<W(b.x0)*p.d||p.x>W(b.x1)*p.d||p.y<W(b.y0)*p.d||p.y>W(b.y1)*p.d)return;
            const auto shape=outlines[index];
            if((left&shape.channel)==shape.channel&&(right&shape.channel)==shape.channel)return;
            int prior=0,later=0;
            const auto ray=[&](unsigned i){
                const auto [a,b]=edges[i];
                const auto ax=W(a.x)*p.d-p.x,bx=W(b.x)*p.d-p.x;
                if((ax<0&&bx<0)||(ax>0&&bx>0)||a.x==b.x)return;
                const auto dx=b.x-a.x,dy=b.y-a.y;
                const W side=dx*(p.y-W(a.y)*p.d)+dy*ax;
                const auto epsilon=det(dx,dy,p.vx,p.vy);
                const auto visit=[&](int sense){
                    const bool u=ax<0||(!ax&&sense*p.vx>0),v=bx<0||(!bx&&sense*p.vx>0);
                    if(u==v)return 0;
                    const auto turn=side?side:sense*epsilon;
                    return (!u&&turn>0)-(u&&turn<0);
                };
                prior+=visit(1);later+=visit(-1);
            };
            if(x_order[index].empty())for(unsigned j=shape.from;j<shape.to;++j)ray(j);
            else for(auto j:x_order[index]){
                if(edge_boxes[j].x0>x)break;
                if(edge_boxes[j].x1>=x)ray(j);
            }
            if(prior)left|=shape.channel;
            if(later)right|=shape.channel;
        });
        const auto tag=[](unsigned bits){
            if((bits&3)==1)return bits&4?4u:2u;
            if((bits&3)==2)return bits&8?5u:3u;
            return 0u;
        };
        return {tag(left),tag(right)};
    }
};

struct Place {
    int whole;
    std::uint64_t remain,den;
    bool operator<(Place b)const{
        return whole!=b.whole?whole<b.whole:W(remain)*b.den<W(b.remain)*den;
    }
    bool operator==(Place b)const{return !(*this<b)&&!(b<*this);}
};

static Place scalar(int a,int b,Fraction t){
    const auto n=W(a)*t.d+W(b-a)*t.n;const auto q=int(n/t.d);
    return {q,std::uint64_t(n-W(q)*t.d),std::uint64_t(t.d)};
}

struct Line {
    int dx,dy;
    I c;
    unsigned tag;
    auto key()const{return std::tie(tag,dx,dy,c);}
};
static Line support(Edge e,unsigned tag){
    int x=e.b.x-e.a.x,y=e.b.y-e.a.y;
    const int d=std::gcd(x,y)*(x<0||(!x&&y<0)?-1:1);
    x/=d;y/=d;
    return {x,y,det(e.a.x,e.a.y,x,y),tag};
}
struct Event {
    Line line;
    Place pos;
    int sign,delta;
    bool candidate;
    bool operator<(const Event& b)const {
        if(line.key()!=b.line.key())return line.key()<b.line.key();
        return pos<b.pos;
    }
};

static void append(std::vector<Event>& out,Line line,Place a,Place b,bool candidate){
    int sign=1;
    if(b<a){std::swap(a,b);sign=-1;}
    if(a==b)throw std::runtime_error("nonpositive boundary span in certificate");
    out.push_back({line,a,sign,1,candidate});
    out.push_back({line,b,sign,-1,candidate});
}

static void require_equal(std::vector<Event>& out){
    std::sort(out.begin(),out.end());
    for(std::size_t i=0;i<out.size();){
        const auto line=out[i].line;
        I forward=0,back=0,candidate=0;
        do{
            const auto pos=out[i].pos;
            do{
                const auto& e=out[i++];
                if(e.candidate)candidate+=e.sign*e.delta;
                else if(e.sign>0)forward+=e.delta;else back+=e.delta;
            }while(i<out.size()&&out[i].line.key()==line.key()&&out[i].pos==pos);
            if((forward&&back)||forward<0||back<0||candidate!=int(forward>0)-int(back>0)){
                std::cerr<<"boundary discrepancy tag="<<line.tag<<" dx="<<line.dx<<" dy="<<line.dy<<" c="<<line.c
                         <<" start="<<pos.whole<<'+'<<pos.remain<<'/'<<pos.den<<'\n';
                throw std::runtime_error("rational filled geometry certificate did not match");
            }
        }while(i<out.size()&&out[i].line.key()==line.key());
        if(forward||back||candidate)throw std::runtime_error("unbalanced boundary certificate");
    }
}

static void prove(Scene& scene,const std::vector<r::Ring>& rings,const std::vector<r::Vertex>& points,int ox,int oy){
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    Search segments(scene.edge_boxes),polygons(scene.outline_boxes);
    constexpr unsigned workers=8;
    std::vector<Event> parts[workers];
    std::thread jobs[workers];
    std::exception_ptr errors[workers]{};
    for(unsigned t=0;t<workers;++t)jobs[t]=std::thread([&,t]{
        try{
            std::vector<Fraction> cuts;
            for(unsigned i=t;i<scene.edges.size();i+=workers){
                auto e=scene.edges[i];const auto bound=scene.edge_boxes[i];
                cuts.clear();cuts.push_back({0,1});cuts.push_back({1,1});
                segments.query(bound,[&](unsigned j){
                    if(i!=j&&meets(bound,scene.edge_boxes[j]))contact(e,scene.edges[j],cuts);
                });
                std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
                for(unsigned j=1;j<cuts.size();++j){
                    const auto l=cuts[j-1],r=cuts[j];
                    const auto [a,b]=scene.classify(probe(e,l,r),polygons);
                    if(a==b)continue;
                    const auto from=e.a.x!=e.b.x?scalar(e.a.x,e.b.x,l):scalar(e.a.y,e.b.y,l);
                    const auto to=e.a.x!=e.b.x?scalar(e.a.x,e.b.x,r):scalar(e.a.y,e.b.y,r);
                    if(a)append(parts[t],support(e,a),from,to,false);
                    if(b)append(parts[t],support(e,b),to,from,false);
                }
            }
        }catch(...){errors[t]=std::current_exception();}
    });
    for(auto& job:jobs)job.join();
    for(auto e:errors)if(e)std::rethrow_exception(e);
    std::size_t n=2ull*points.size();for(const auto& part:parts)n+=part.size();
    std::vector<Event> events;events.reserve(n);
    for(auto& part:parts){events.insert(events.end(),part.begin(),part.end());std::vector<Event>().swap(part);}
    std::cout<<"source_edges="<<scene.edges.size()<<" source_events="<<events.size()<<" contact_winding_s="
             <<std::chrono::duration<double>(Clock::now()-start).count()<<std::endl;
    for(const auto& ring:rings)for(unsigned j=0;j<ring.count;++j){
        auto a=points.at(ring.first+j),b=points.at(ring.first+(j+1)%ring.count);
        a.x+=ox;a.y+=oy;b.x+=ox;b.y+=oy;
        const auto on=[](Edge e,r::Vertex p){
            return (e.b.x-e.a.x)*(W(p.y-e.a.y)*p.den+p.ry)==(e.b.y-e.a.y)*(W(p.x-e.a.x)*p.den+p.rx);
        };
        const Box hit{a.x,a.y,a.x+bool(a.rx),a.y+bool(a.ry)};
        unsigned any=UINT_MAX;
        segments.query(hit,[&](unsigned j){
            if(any==UINT_MAX&&meets(hit,scene.edge_boxes[j])&&on(scene.edges[j],a)&&on(scene.edges[j],b))any=j;
        });
        if(any==UINT_MAX)throw std::runtime_error("reported boundary is not on a source or allowance support");
        const auto line=support(scene.edges[any],ring.tag);
        const auto part=[&](r::Vertex p){return line.dx?Place{p.x,p.rx,p.den}:Place{p.y,p.ry,p.den};};
        append(events,line,part(a),part(b),true);
    }
    require_equal(events);
    std::cout<<"exact_certificate_passed=1 all_oriented_events="<<events.size()<<" wall_s="
             <<std::chrono::duration<double>(Clock::now()-start).count()<<'\n';
}

int main(int argc,char** argv){
    if(argc!=7&&argc!=9)return 2;
    try{
        auto* memory=std::pmr::new_delete_resource();
        h::Source a(argv[1],nullptr,0,memory,1<<20),b(argv[2],nullptr,0,memory,1<<20);
        const auto old=a.select_top(argv[3]),latest=b.select_top(argv[3]);
        const std::string_view layer_text(argv[4]);
        const auto colon=layer_text.find(':');
        const auto layer=(unsigned(std::stoul(std::string(layer_text.substr(0,colon))))<<16) |
            (colon==std::string_view::npos?0:unsigned(std::stoul(std::string(layer_text.substr(colon+1)))));
        a.summarize(old);b.summarize(latest);
        if(std::string_view(argv[6])=="layers"){
            std::set<unsigned> keys;
            for(const auto& [k,_]:a.cells[old].layers)keys.insert(k);
            for(const auto& [k,_]:b.cells[latest].layers)keys.insert(k);
            std::cout<<'[';
            bool first=true;
            for(auto x:keys){if(!first)std::cout<<',';first=false;std::cout<<'['<<(x>>16)<<','<<(x&65535)<<']';}
            std::cout<<"]\n";
            return 0;
        }
        const auto layer_box=[&](const h::Source& source,unsigned top){
            const auto& layers=source.cells[top].layers;
            auto item=layers.find(layer);
            return item==layers.end()?h::Bounds{}:item->second;
        };
        const auto ab=layer_box(a,old),bb=layer_box(b,latest);
        if(!ab.polygons&&!bb.polygons){
            if(std::string_view(argv[6])=="list")std::cout<<"{\"origin\":[0,0],\"bands\":[]}\n";
            else if(std::string_view(argv[5])!="-")throw std::runtime_error("unexpected output on an absent source layer");
            else std::cout<<"exact_certificate_passed=1 absent_layer=1\n";
            return 0;
        }
        const auto bounds=ab.polygons?(bb.polygons?h::unite(ab.box,bb.box):ab.box):bb.box;
        if(std::string_view(argv[6])=="list"){
            struct Y { I low,high; std::uint64_t vertices; };
            std::vector<Y> rows;
            for(auto* src:{&a,&b})src->visit(src==&a?old:latest,{},layer,false,[](auto){return true;},
                 [&](const auto& shape,auto,auto box){if(shape.points>=3)rows.push_back({box.y0,box.y1,shape.points});});
            std::sort(rows.begin(),rows.end(),[](auto a,auto b){return a.low<b.low;});
            std::cout<<"{\"origin\":["<<bounds.x0<<','<<bounds.y0<<"],\"bands\":[";
            for(unsigned i=0,j=0;i<rows.size();i=j){
                if(i)std::cout<<',';
                auto span=rows[i];
                for(j=i+1;j<rows.size()&&(rows[j].low<=span.high||span.vertices<131072);++j){
                    span.high=std::max(span.high,rows[j].high);span.vertices+=rows[j].vertices;
                }
                std::cout<<'['<<span.low<<','<<span.high<<','<<span.vertices<<']';
            }
            std::cout<<"]}\n";
            return 0;
        }
        const auto low=argc==9?std::stoll(argv[7]):bounds.y0,high=argc==9?std::stoll(argv[8]):bounds.y1;
        if(std::string_view(argv[5])=="-"){
            // Raw equality is an exact proof of empty coverage and doesn't
            // decode equal paths. It is deliberately not a hash equality.
            struct Ref { const h::Shape* shape; h::Placement at; };
            std::vector<Ref> left;
            const auto keep=[&](auto box){return box.y0<=high&&box.y1>=low;};
            a.visit(old,{},layer,false,keep,[&](const h::Shape& shape,h::Placement at,auto){
                if(shape.points>=3)left.push_back({&shape,at});
            });
            std::size_t ordinal=0;
            bool same=true;
            b.visit(latest,{},layer,false,keep,[&](const h::Shape& shape,h::Placement at,auto){
                if(shape.points<3||!same)return;
                if(ordinal==left.size()){same=false;return;}
                const auto prev=left[ordinal++];
                if(!(prev.at==at)||prev.shape->raw_count!=shape.raw_count){same=false;return;}
                const auto n=8ull*shape.raw_count;
                same=std::memcmp(a.file.read(prev.shape->offset,n),b.file.read(shape.offset,n),n)==0;
            });
            if(same&&ordinal==left.size()){
                a.file.verify_unchanged();b.file.verify_unchanged();
                std::cout<<"exact_certificate_passed=1 equal_source_paths="<<ordinal<<'\n';return 0;
            }
        }
        if(bounds.x1-bounds.x0>=(1ll<<30)||bounds.y1-bounds.y0>=(1ll<<30))throw std::range_error("certificate frame exceeds compact predicates");
        Scene scene;
        std::vector<XY> row;
        for(auto* src:{&a,&b})src->visit(src==&a?old:latest,{},layer,false,[&](auto box){return box.y0<=high&&box.y1>=low;},
               [&](const auto& shape,auto pose,auto){
                   if(shape.points<3)return;
                   row.clear();const auto* bytes=src->file.read(shape.offset,8ull*shape.raw_count);
                   auto previous=h::xy(bytes);
                   for(unsigned j=1;j<shape.raw_count;++j){
                       const auto p=h::xy(bytes+8ull*j);
                       if(p==previous)continue;
                       const auto q=pose.apply(previous);
                       row.push_back({int(q.x-bounds.x0),int(q.y-bounds.y0)});previous=p;
                   }
                   if(row.size()!=shape.points)throw std::runtime_error("source vertices changed before verification");
                   scene.add(row,src==&a?1:2);
               });
        a.file.verify_unchanged();b.file.verify_unchanged();
        if(std::string_view(argv[5])=="-"){prove(scene,{},{},0,0);return 0;}
        std::ifstream data(argv[5],std::ios::binary);
        I header[4]{};
        if(!data.read(reinterpret_cast<char*>(header),sizeof(header))||header[2]<0||header[3]<0)throw std::runtime_error("invalid proof geometry header");
        std::vector<r::Ring> rings(header[2]);std::vector<r::Vertex> points(header[3]);
        if(!data.read(reinterpret_cast<char*>(rings.data()),rings.size()*sizeof(r::Ring))||
           !data.read(reinterpret_cast<char*>(points.data()),points.size()*sizeof(r::Vertex)))throw std::runtime_error("incomplete proof geometry");
        if(std::string_view(argv[6])!="raw")throw std::invalid_argument("expected the raw diagnostic format");
        prove(scene,rings,points,int(header[0]-bounds.x0),int(header[1]-bounds.y0));
    }catch(const std::exception& exc){std::cerr<<exc.what()<<'\n';return 2;}
}
