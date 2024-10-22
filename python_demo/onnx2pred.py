import onnxruntime
import io
class V5onnx2pred:
    def __init__(self, p):
        self.p = p
    def predict(self, img):
        session = onnxruntime.InferenceSession(self.p)
        
        print(onnxruntime.__version__)
        
        input_name = session.get_inputs()[0].name
        label_name = session.get_outputs()[0].name
        # binary_file = open("Example.bin", "wb")
        img.tofile('output_file.bin')
        pred = session.run([label_name], {input_name: img})[0]
        return pred

class V8onnx2pred:
    def __init__(self, p):
        self.p = p
    def predict(self, img):
        session = onnxruntime.InferenceSession(self.p)
        input_name = session.get_inputs()[0].name
        label_name0 = session.get_outputs()[0].name
        pred0 = session.run([label_name0], {input_name: img})[0]
        return pred0