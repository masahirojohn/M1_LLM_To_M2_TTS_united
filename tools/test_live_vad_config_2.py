from google.genai import types

for enum_name in ["ActivityHandling", "StartSensitivity", "EndSensitivity", "TurnCoverage"]:
    obj = getattr(types, enum_name, None)
    print("\n==", enum_name, "==")
    print(obj)
    if obj is not None:
        try:
            print(list(obj))
        except Exception as e:
            print("enum_list_error:", type(e).__name__, e)

def try_case(name, fn):
    print("\n==", name, "==")
    try:
        cfg = fn()
        print("OK:", cfg)
    except Exception as e:
        print("NG:", type(e).__name__, e)

try_case("aad_silence_900", lambda: types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            disabled=False,
            silence_duration_ms=900,
        )
    ),
))
