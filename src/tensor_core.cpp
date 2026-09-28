#include "tensor/tensor_core.h"
#include <cstdio>
#include <iostream>
#include <stdexcept>

Tensor::Tensor(const std::vector<size_t> &shape) {
  this->shape = shape;
  strides.resize(shape.size());
  size_t temp = 1;
  for (size_t i = shape.size(); i > 0; --i) {
    strides[i - 1] = temp;
    temp *= shape[i - 1];
  }
  data = new float[temp];
  total = temp;
}
Tensor::~Tensor() { delete[] data; }
Tensor::Tensor(const Tensor &other) {
  shape = other.shape;
  strides = other.strides;
  total = other.total;
  this->cont=other.cont;

  data = new float[total];

  for (size_t i = 0; i < total; i++) {
    this->data[i] = other.data[i];
  }
}
Tensor &Tensor::operator=(const Tensor &other) {
  if (this == &other) {
    return *this;
  }

  float *new_data = new float[other.total];
  for (size_t i = 0; i < other.total; i++) {
    new_data[i] = other.data[i];
  }
  delete[] data;
  data = new_data;
  shape = other.shape;
  strides = other.strides;
  total = other.total;
  this->cont=other.cont;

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
Tensor& Tensor::transpose() {
  if (shape.size() != 2) {
    throw std::logic_error("only works for 2d yet.\n");
  }
  
  std::swap(shape[0], shape[1]);
  std::swap(strides[0], strides[1]);
  this->cont=false;
  return *this;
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

  if(this->shape.size()!=other.shape.size()){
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

  if(this->shape.size()!=other.shape.size()){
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