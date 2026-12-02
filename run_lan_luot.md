## Mục tiêu là tạo hai chương trình độc lập:
- pWord2Vec: phiên bản tối ưu hóa HogBatch, sử dụng OpenMP.
- word2vec: phiên bản gốc của Google, sử dụng Hogwild SGD và OpenMP.

## 2 threads
/usr/bin/time -f "%e" \
./pWord2Vec \
    -train data/text8 \
    -output results/embeddings/text8_t2.txt \
    -size 300 \
    -window 5 \
    -negative 5 \
    -sample 1e-4 \
    -threads 2 \
    -binary 0 \
    -iter 5 \
    -min-count 5 \
    -batch-size 11 \
    2> results/throughput/t2.log



## 4 threads
/usr/bin/time -f "%e" \
./pWord2Vec \
    -train data/text8 \
    -output results/embeddings/text8_t4.txt \
    -size 300 \
    -window 5 \
    -negative 5 \
    -sample 1e-4 \
    -threads 4 \
    -binary 0 \
    -iter 5 \
    -min-count 5 \
    -batch-size 11 \
    2> results/throughput/t4.log

## 8 threads
/usr/bin/time -f "%e" \
./pWord2Vec \
    -train data/text8 \
    -output results/embeddings/text8_t8.txt \
    -size 300 \
    -window 5 \
    -negative 5 \
    -sample 1e-4 \
    -threads 8 \
    -binary 0 \
    -iter 5 \
    -min-count 5 \
    -batch-size 11 \
    2> results/throughput/t8.log

## 16 threads
/usr/bin/time -f "%e" \
./pWord2Vec \
    -train data/text8 \
    -output results/embeddings/text8_t16.txt \
    -size 300 \
    -window 5 \
    -negative 5 \
    -sample 1e-4 \
    -threads 16 \
    -binary 0 \
    -iter 5 \
    -min-count 5 \
    -batch-size 11 \
    2> results/throughput/t16.log

