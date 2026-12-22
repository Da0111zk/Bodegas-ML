import json
import os
from .inventory import get_inventory, recommend_replenishment
from .ml import load_models

SYSTEM_PROMPT = """
Eres un asistente para una plataforma académica de bodegas.
Responde en español. Para informar stock o recomendar reposición DEBES llamar a una herramienta.
Nunca inventes cifras, IDs, existencias ni resultados. Si falta producto_id o bodega_id, pregunta por ellos.
Distingue siempre ventas históricas M5 de inventario sintético. No afirmes que el inventario pertenece a Walmart.
Explica que la cantidad sugerida es una simulación y no genera órdenes ni modifica datos.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "consultar_inventario",
            "description": "Consulta el inventario sintético de un producto en una bodega.",
            "parameters": {
                "type": "object",
                "properties": {
                    "producto_id": {"type": "integer"},
                    "bodega_id": {"type": "integer"}
                },
                "required": ["producto_id", "bodega_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "recomendar_reposicion",
            "description": "Calcula una recomendación de reposición usando pronóstico diario M5 e inventario sintético.",
            "parameters": {
                "type": "object",
                "properties": {
                    "producto_id": {"type": "integer"},
                    "bodega_id": {"type": "integer"}
                },
                "required": ["producto_id", "bodega_id"],
                "additionalProperties": False
            }
        }
    }
]

def answer_question(question: str):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("LLM no configurado: define OPENAI_API_KEY y OPENAI_MODEL en el entorno.")
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]
    first = client.chat.completions.create(
        model=model_name, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0
    )
    message = first.choices[0].message
    if not message.tool_calls:
        return {"answer": message.content or "No pude responder con los datos disponibles.", "tools_used": []}
    messages.append(message)
    used = []
    bundle = None
    for tool_call in message.tool_calls:
        name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        product = int(args["producto_id"])
        warehouse = int(args["bodega_id"])
        if name == "consultar_inventario":
            result = get_inventory(product, warehouse)
        elif name == "recomendar_reposicion":
            if bundle is None:
                bundle = load_models()
            result = recommend_replenishment(product, warehouse, bundle)
        else:
            result = {"error": "Herramienta no permitida"}
        used.append(name)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result, ensure_ascii=False, default=str)
        })
    final = client.chat.completions.create(
        model=model_name, messages=messages, temperature=0
    )
    return {"answer": final.choices[0].message.content or "", "tools_used": used}
