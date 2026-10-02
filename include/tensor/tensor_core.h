#pragma once

#include <memory>
#include<vector>

class Tensor{
    private:
        friend class Value;
        
        std::shared_ptr<float[]> data;
        size_t total=0;
        bool cont=true;
    public:
    std::vector<size_t> shape;
        std::vector<size_t> strides;
    // for gtests
    std::shared_ptr<float[]> data_ptr() { return data; }
    const std::shared_ptr<float[]> data_ptr() const { return data; }
     bool cont_ptr() const {return cont;}


    explicit Tensor(const std::vector<size_t>& shape={});
    ~Tensor();
    Tensor transpose() const;
    Tensor contiguous() const;

    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);

    Tensor operator+(const Tensor& other)const;
    Tensor operator*(const Tensor& other)const;
    Tensor matmul(const Tensor& other)const ;
    Tensor broadcast_to(const std::vector<size_t>& target_shape)const;
    Tensor& operator+=(const Tensor& other);

    float& operator()(const std::vector<size_t>& indices);
    
    const float& operator()(const std::vector<size_t>& indices) const;
    
    
    size_t size() const {
        return total;
    }

    float& operator[](size_t i) {
        return data[i];
    }
    const float& operator[](size_t i) const {
        return data[i];
    }

};


