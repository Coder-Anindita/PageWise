from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(model="gpt-6.2-sol")

# Use the plain model (not with_structured_output) so we get the raw
# AIMessage back, which carries the token counts.
output = model.invoke("Explain how a car engine works in two sentences.")

print(output.content)
print()

usage = output.usage_metadata
print("input tokens: ", usage["input_tokens"])   # your prompt
print("output tokens:", usage["output_tokens"])  # the model's reply
print("total tokens: ", usage["total_tokens"])

# Full breakdown (includes details like cached or reasoning tokens if any)
print("\nfull usage_metadata:", usage)
