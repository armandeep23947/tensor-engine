#include "tensor/value.h"
#include "tensor/tensor_core.h"
#include <memory>

Value::Value(Tensor data, const std::vector<std::shared_ptr<Value>> &previous,
             const std::string &operations) {
  this->data = data;
  this->gradient=Tensor(data.shape);
  for(size_t i=0;i<data.total;i++){
   this->gradient.data[i] = 0;
  }
  
  this->prev = previous;
  this->operations = operations;
  this->back_step = []() {};
}

std::shared_ptr<Value> operator+(std::shared_ptr<Value> a,
                                 std::shared_ptr<Value> b) {
  // converting float to shared_ptr<Value>
  std::shared_ptr<Value> C = std::make_shared<Value>(
      a->data + b->data, std::vector<std::shared_ptr<Value>>{a, b}, "+");

  for(size_t i=0;i<C->data.size();i++){
   C->gradient.data_ptr()[i] = 0;
  }
 
  Value *raw_C = C.get();
  C->back_step = [a, b, raw_C]() {
   
      a->gradient+=raw_C->gradient;
      b->gradient+=raw_C->gradient;
    
  
  };

  return C;
}

std::shared_ptr<Value> operator*(std::shared_ptr<Value> a,
                                 std::shared_ptr<Value> b) {
  // converting float to shared_ptr<Value>
  std::shared_ptr<Value> C = std::make_shared<Value>(
      a->data * b->data, std::vector<std::shared_ptr<Value>>{a, b}, "*");

  for(size_t i=0;i<C->data.size();i++){
   C->gradient.data_ptr()[i] = 0;
  }
  
  Value *raw_C = C.get();
  C->back_step = [a, b, raw_C]() {
   
      a->gradient+=b->data*raw_C->gradient;
      b->gradient+=a->data*raw_C->gradient;
    
  };

  return C;
}

std::shared_ptr<Value> Value::relu() {
  auto a = shared_from_this();
  Tensor out_data(this->data.shape);
  for(size_t i=0;i<this->data.size();i++){
    out_data[i]=std::max((float)0,this->data[i]);
  }
  std::shared_ptr<Value> C =
      std::make_shared<Value>( this->data,
                              std::vector<std::shared_ptr<Value>>{a}, "relu");

  for(size_t i=0;i<C->data.size();i++){
   C->gradient.data_ptr()[i] = 0;
  }

  Value *raw_C = C.get();
  C->back_step = [a, raw_C]() {
    for(size_t i=0;i<a->gradient.size();i++){
    a->gradient.data_ptr()[i] += (a->data[i] > 0.0f ? 1.0f : 0.0f) * raw_C->gradient.data_ptr()[i];}
  };

  return C;
}
void Value::build_topo(std::shared_ptr<Value> current,
                       std::set<Value *> &visited,
                       std::stack<std::shared_ptr<Value>> &topo) {
  visited.insert(current.get());
  for (auto x : current->prev) {
    // x is Value  visited is  Value*, using x.get()
    if (visited.find(x.get()) == visited.end()) {
      build_topo(x, visited, topo);
    }
  }
  topo.push(current);
}
void Value::backward() {
  std::stack<std::shared_ptr<Value>> st;
  auto a = shared_from_this();
  std::set<Value *> visited;

  build_topo(a, visited, st);

  for(size_t i=0;i<this->data.size();i++){
   this->gradient.data_ptr()[i] = 1.0f;
  }
  

  while (!st.empty()) {
    auto node = st.top();
    st.pop();
    node->back_step();
  }
}

std::shared_ptr<Value> matmul(std::shared_ptr<Value> a,std::shared_ptr<Value> b){
  Tensor out_data=a->data.matmul(b->data);
  std::shared_ptr<Value> C=std::make_shared<Value>(out_data,std::vector<std::shared_ptr<Value>> {a,b},"matmul");

  Value* raw_C=C.get();
  C->back_step=[a,b,raw_C](){
    a->gradient+=raw_C->gradient.matmul(b->data.transpose());
    b->gradient+=a->data.transpose().matmul(raw_C->gradient);
  };
  return C;
}
