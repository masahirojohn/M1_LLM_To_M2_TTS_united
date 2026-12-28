from google.genai import types

def try_case(name, fn):
    print("\n==", name, "==")
    try:
        cfg = fn()
        print("OK:", cfg)
    except Exception as e:
        print("NG:", type(e).__name__, e)

try_case("default", lambda: types.LiveConnectConfig(
    response_modalities=["AUDIO"],
))

try_case("auto_activity_detection_false_candidate", lambda: types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            disabled=False,
        )
    ),
))
