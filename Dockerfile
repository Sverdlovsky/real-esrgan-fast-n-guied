FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

RUN apt -y update && apt -y install git build-essential yasm cmake libtool libc6 libc6-dev unzip wget libnuma1 libnuma-dev
RUN git clone https://git.videolan.org/git/ffmpeg/nv-codec-headers.git /opt/nv-codec-headers/
RUN git clone https://git.ffmpeg.org/ffmpeg.git /opt/ffmpeg/

WORKDIR /opt/nv-codec-headers/
RUN make install

WORKDIR /opt/ffmpeg/
RUN ./configure --enable-nonfree --enable-cuda-nvcc --enable-libnpp --extra-cflags=-I/usr/local/cuda/include --extra-ldflags=-L/usr/local/cuda/lib64 --disable-static --enable-shared
RUN make -j 8 && make install

ADD test /refg/

CMD ["python", "test/test.py"]
#CMD ["python", "bin/App.py"]