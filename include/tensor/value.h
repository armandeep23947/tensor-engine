#include <set>
#include <vector>
#include <stack>
#include <memory>
#include<functional>
#include "tensor_core.h"


// enables to object to hand out shared_ptr s to itself
class Value: public std::enable_shared_from_this<Value>{
    private:
    

    void build_topo(std::shared_ptr<Value> current, std::set<Value*>& visited, std::stack<std::shared_ptr<Value>>& topo);
    // parent nodes
    std::vector<std::shared_ptr<Value>> prev;
    //operations
    std::string operations;
    //backwards clause
     

    public:
    Tensor data;
    Tensor gradient;
    std::function<void()> back_step;
    Value(Tensor data,const std::vector<std::shared_ptr<Value>>& previous={},const std::string & operations="");

    friend std::shared_ptr<Value> operator+(std::shared_ptr<Value> a,std::shared_ptr<Value> b);
    friend std::shared_ptr<Value> operator*(std::shared_ptr<Value> a,std::shared_ptr<Value> b);
    std::shared_ptr<Value> relu();
    friend std::shared_ptr<Value> matmul(std::shared_ptr<Value> a,std::shared_ptr<Value> b);

    void backward();
    

};
