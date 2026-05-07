from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import pyttsx3

# 🧠 Load a chat-friendly model (feel free to try others)
model_name = "microsoft/DialoGPT-medium"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# 🗣️ Text-to-speech
engine = pyttsx3.init()
def speak(text):
    engine.say(text)
    engine.runAndWait()

# 🗨️ Chat loop
chat_history_ids = None
print("Start chatting with your local AI (type 'exit' to quit):")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        break

    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')

    # Append new input to chat history
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if chat_history_ids is not None else new_input_ids

    # Generate response
    chat_history_ids = model.generate(bot_input_ids, max_length=1000, pad_token_id=tokenizer.eos_token_id)

    # Decode and display
    response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    print("🤖:", response)
    speak(response)
