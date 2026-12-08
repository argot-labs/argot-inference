# CPU-only image. No Python at run time; the model is mounted, not baked in.
FROM rust:1.100.1-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends unzip && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY scripts/fetch_onnxruntime.sh scripts/
RUN bash scripts/fetch_onnxruntime.sh /opt/ort \
 && ln -s "$(ls /opt/ort/libonnxruntime.so* | head -1)" /opt/ort/onnxruntime.so
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates/ crates/
# only the server: the hybrid tools are not part of the image
RUN cargo build --release --locked -p argot-server
# the binary links these crates statically, so their licence texts travel with the image
RUN cargo vendor --locked /tmp/vendor >/dev/null \
 && mkdir -p /out/third-party \
 && cd /tmp/vendor \
 && find . -type f \( -iname 'LICEN[CS]E*' -o -iname 'COPYING*' -o -iname 'COPYRIGHT*' -o -iname 'NOTICE*' -o -iname 'UNLICENSE*' \) \
      -exec cp --parents {} /out/third-party/ \; \
 && for crate in */; do echo "${crate%/}: $(sed -n 's/^license *= *"\(.*\)"/\1/p' "$crate/Cargo.toml" | head -1)"; done > /out/third-party/CRATES.txt

FROM debian:bookworm-slim
LABEL org.opencontainers.image.source="https://github.com/argot-labs/argot-inference" \
      org.opencontainers.image.description="Text embeddings on small CPU-only machines" \
      org.opencontainers.image.licenses="Apache-2.0"
RUN useradd --system --uid 10001 --no-create-home argot
COPY --from=build /opt/ort/ /opt/ort/
COPY --from=build /src/target/release/argot-inference /usr/local/bin/
COPY tests/fixtures/golden.json /usr/share/argot-inference/golden.json
COPY LICENSE NOTICE /usr/share/argot-inference/
COPY --from=build /out/third-party/ /usr/share/argot-inference/third-party/
ENV ORT_DYLIB_PATH=/opt/ort/onnxruntime.so \
    ARGOT_MODEL_DIR=/model \
    ARGOT_THREADS=2 \
    ARGOT_SESSIONS=1 \
    ARGOT_LISTEN=0.0.0.0:8080
USER argot
EXPOSE 8080
# inside the container 0.0.0.0 is needed; publish the port on 127.0.0.1 unless a proxy fronts it
ENTRYPOINT ["argot-inference"]
CMD ["serve"]
