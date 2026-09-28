#pragma once

#include<vector>

class Tensor{
    private:
        std::vector<size_t> shape;
        std::vector<size_t> strides;
        float* data;
        size_t total=0;
        bool cont=true;
    public:
    // for gtests
    float* data_ptr() { return data; }
    const float* data_ptr() const { return data; }
     bool cont_ptr() const {return cont;}


    explicit Tensor(const std::vector<size_t>& shape);
    ~Tensor();
    Tensor& transpose();
    Tensor contiguous() const;

    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);

    Tensor operator+(const Tensor& other)const;
    Tensor operator*(const Tensor& other)const;

    float& operator()(const std::vector<size_t>& indices);
    const float& operator()(const std::vector<size_t>& indices) const;

};


