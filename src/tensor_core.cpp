#include "tensor/tensor_core.h"
#include <cstdio>

#include <memory>
#include <stdexcept>

Tensor::Tensor(const std::vector<size_t> &shape) {
  this->shape = shape;
  strides.resize(shape.size());
  size_t temp = 1;
  for (size_t i = shape.size(); i > 0; --i) {
    strides[i - 1] = temp;
    temp *= shape[i - 1];
  }
  data = std::make_shared<float[]>(temp);
  total = temp;
}


Tensor::~Tensor() {}
Tensor::Tensor(const Tensor &other) {
  shape = other.shape;
  strides = other.strides;
  total = other.total;
  this->cont=other.cont;
  this->data=other.data;
  
}
Tensor &Tensor::operator=(const Tensor &other) {
  if (this == &other) {
    return *this;
  }
  
  
  this->data = other.data;
  shape = other.shape;
  strides = other.strides;
  total = other.total;
  cont=other.cont;

  return *this;
}
float &Tensor::operator()(const std::vector<size_t> &indices) {

  if (indices.size() != this->shape.size()) {
    throw std::out_of_range(
        "Tensor rank mismatch: incorrect number of indices.\n");
  }

  for (size_t i = 0; i < indices.size(); i++) {
    if (indices[i] >= this->shape[i])
      throw std::out_of_range("Tensor index out of bounds!\n");
  }
  size_t to_access = 0;
  for (size_t i = 0; i < indices.size(); i++) {
    to_access += strides[i] * indices[i];
  }
  return data[to_access];
}


const float &Tensor::operator()(const std::vector<size_t> &indices) const {

  if (indices.size() != this->shape.size()) {
    throw std::out_of_range(
        "Tensor rank mismatch: incorrect number of indices.\n");
  }

  for (size_t i = 0; i < indices.size(); i++) {
    if (indices[i] >= this->shape[i])
      throw std::out_of_range("Tensor index out of bounds!\n");
  }
  size_t to_access = 0;
  for (size_t i = 0; i < indices.size(); i++) {
    to_access += strides[i] * indices[i];
  }
  return data[to_access];
}

// limited to 2D shapes only for now
Tensor Tensor::transpose() const {
  if (shape.size() != 2) {
    throw std::logic_error("only works for 2d yet.\n");
  }
  Tensor C=*this;
  std::swap(C.shape[0],C.shape[1]);
  std::swap(C.strides[0],C.strides[1]);
  C.cont=false;
  return C;
}

Tensor Tensor::contiguous() const{
  if(this->cont){
    return *this;
  }
   Tensor C(this->shape);
  std::vector<size_t> idx(this->shape.size(),0);
  for(size_t i=0;i<this->total;i++){
   C.data[i]=(*this)(idx);
   for(int d=this->shape.size()-1;d>=0;--d){
    idx[d]++;
    if(idx[d]<shape[d]){
      break;
    }
    else{
      idx[d]=0;
    }
   }
  }

  return C;
}

Tensor Tensor::operator+(const Tensor &other) const {
   
  if (this->shape == other.shape && this->cont && other.cont) {
    Tensor C(this->shape);
    for (size_t i = 0; i < this->total; i++) {
    C.data[i] =this->data[i]+other.data[i];
    
  }return C;
  }

  if(this->shape!=other.shape){
    throw std::invalid_argument("Dimensions doesn't match.\n");
  }
 
  Tensor C(this->shape);
  std::vector<size_t> idx(this->shape.size(),0);
  for (size_t i = 0; i < this->total; i++) {
    C.data[i] = (*this)(idx) + other(idx); 
    
    for(int d = this->shape.size() - 1; d >= 0; --d) {
        idx[d]++;
        if(idx[d] < this->shape[d]) break;
        else idx[d] = 0;
    }
  }
  
  return C;
}

Tensor Tensor::operator*(const Tensor &other) const {
   if (this->shape == other.shape && this->cont && other.cont) {
    Tensor C(this->shape);
    for (size_t i = 0; i < this->total; i++) {
    C.data[i] =this->data[i]*other.data[i];
    
  }return C;
  }

  if(this->shape!=other.shape){
    throw std::invalid_argument("Dimensions doesn't match.\n");
  }
 
  Tensor C(this->shape);
  std::vector<size_t> idx(this->shape.size(),0);
  for (size_t i = 0; i < this->total; i++) {
    C.data[i] = (*this)(idx) * other(idx); 
    
    for(int d = this->shape.size() - 1; d >= 0; --d) {
        idx[d]++;
        if(idx[d] < this->shape[d]) break;
        else idx[d] = 0;
    }
  }
  
  return C;
}

Tensor Tensor::broadcast_to(const std::vector<size_t>& target_shape)const{
if(this->shape.size()>target_shape.size()){
  throw std::logic_error("Can't broadcast to smaller dimensions.\n");

}
Tensor result=*this;
while(result.shape.size()<target_shape.size()){
  result.shape.insert(result.shape.begin(),1);
  result.strides.insert(result.strides.begin(),0);
  
}

for(size_t i=0;i<target_shape.size();i++){
  if(result.shape[i]==target_shape[i]){
    continue;
  }
  if(result.shape[i]==1){
    result.shape[i]=target_shape[i];
    result.strides[i]=0;
    result.cont=false;
  }
  else{
    throw std::logic_error("Shapes are not compatible.\n");
  }
}

return result;
}

// for 2D tensors only for now
Tensor Tensor::matmul(const Tensor& other )const{
  if(this->shape.size()!=2 || other.shape.size()!=2){
    throw std::logic_error("Dimension doesn't match up.\n");
    
  }
  if( this->shape[1]!=other.shape[0]){
        throw std::logic_error("Inner dimension doesn't match up for matmul.\n");
  }

  
  Tensor C({this->shape[0],other.shape[1]});

  // strides
  size_t a1=this->strides[0];
  size_t a2=this->strides[1];
  size_t b1=other.strides[0];
  size_t b2=other.strides[1];
  size_t c1=C.strides[0];
  size_t c2=C.strides[1];

  for(size_t i=0;i<this->shape[0];i++){
    for(size_t k=0;k<other.shape[1];k++){
    
     float a_val = this->data[i * a1 + k * a2];
       for(size_t j=0;j<this->shape[1];j++){
        C.data[i*c1+j*c2]+=a_val*other.data[k*b1+j*b2];
       }

     
    }
  }


  return C;
}


Tensor& Tensor::operator+=(const Tensor& other) {
    // For now, assume they are the same shape and contiguous
    for(size_t i=0; i<this->total; i++){
        this->data[i] += other.data[i];
    }
    return *this;
}