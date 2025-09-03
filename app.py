import gradio as gr

from inference import remove_watermark


def inference_fn(img):
    return remove_watermark(img)


demo = gr.Interface(
    fn=inference_fn,
    inputs=gr.Image(type="pil"),
    outputs=gr.Image(type="pil"),
    title="商标图样水印去除",
    description="上传一张带水印的图片，模型会尝试去除水印"
)

if __name__ == "__main__":
    demo.launch(server_name='0.0.0.0')
