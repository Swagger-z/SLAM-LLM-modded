from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "/data/zhengjie/research/Qwen_postprocess/LLaMA-Factory/Qwen2-72B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    attn_implementation="flash_attention_2",
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

message_batch = [
    [{"role": "user", "content": """Correct the homophones errors in Chinese characters according to the Pinyin sequence，do not output any content except for the corrected Chinese characters. Pinyin sequence：{lǐ jiā chéng shǒu cì huí yìng chè sī chuán wén duì zhōng guó fā zhǎn chōng mǎn xìn xīn}，Chinese characters：{李家诚首次回应撤司传闻对中国发展充满信心}"""}],
    [{"role": "user", "content": """Correct the homophones errors in Chinese characters according to the Pinyin sequence，do not output any content except for the corrected Chinese characters. Pinyin sequence：{lǐ nà yī shēn sù sè xiū xián zhuāng}，Chinese characters：{李娜一身素色休闲装}"""}],
]
text_batch = tokenizer.apply_chat_template(
    message_batch,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs_batch = tokenizer(text_batch, return_tensors="pt", padding=True).to(model.device)

generated_ids_batch = model.generate(
    **model_inputs_batch,
    max_new_tokens=512,
)
generated_ids_batch = generated_ids_batch[:, model_inputs_batch.input_ids.shape[1]:]
response_batch = tokenizer.batch_decode(generated_ids_batch, skip_special_tokens=True)

for r in response_batch:
    print(f"response: {r}")

# /data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/local/qwen_zeroshot_infer.py sk-5d9d0e6ae55142388ef70cb9a9ab0daf