from google.genai import types
import inspect

names = [
    "LiveConnectConfig",
    "AutomaticActivityDetection",
    "RealtimeInputConfig",
    "ActivityHandling",
    "StartSensitivity",
    "EndSensitivity",
]

for name in names:
    obj = getattr(types, name, None)
    print("\n==", name, "==")
    print(obj)
    if obj is not None:
        try:
            print(inspect.signature(obj))
        except Exception as e:
            print("signature_error:", type(e).__name__, e)
        print("annotations:", getattr(obj, "__annotations__", None))
