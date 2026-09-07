"""Standalone script to build a TensorRT engine from an ONNX model on Jetson Nano.
Compatible with Python 3.6 and TensorRT 8.2.
"""

import sys
import tensorrt as trt

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 build_engine.py <input.onnx> <output.engine>")
        sys.exit(1)

    onnx_path = sys.argv[1]
    engine_path = sys.argv[2]

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    
    # EXPLICIT_BATCH flag is required for ONNX parsing
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX model from {onnx_path}...")
    with open(onnx_path, "rb") as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            sys.exit(1)

    print("ONNX parsed successfully. Configuring builder...")
    config = builder.create_builder_config()
    
    # Allocate 2GB workspace for the builder
    config.max_workspace_size = 2 * (1024 * 1024 * 1024)
    config.set_flag(trt.BuilderFlag.FP16)

    print("Building TensorRT engine (this may take 5-15 minutes)...")
    engine = builder.build_engine(network, config)
    if engine is None:
        print("ERROR: Failed to build the engine.")
        sys.exit(1)

    print(f"Saving engine to {engine_path}...")
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

    print("Done! Engine successfully built.")

if __name__ == "__main__":
    main()
