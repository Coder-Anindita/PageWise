from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()
model = ChatOpenAI(model="gpt-6.2-sol")

# A question that would normally get a long, multi-paragraph answer,
# so we can see whether the system rule actually constrains the model.
question = "Explain how a car engine works."

messages = [
    SystemMessage(content="Answer like a mad person."),
    HumanMessage(content=question),
]

output = model.invoke(messages)
print(output.content)


