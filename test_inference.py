import requests
import os
import time

BASE_URL = "https://mariecoderinc--anima-inference-animainference-web.modal.run"

def run_test(model_name: str, output_file: str):
    print(f"\n==========================================")
    print(f"Testing model: {model_name} -> {output_file}")
    print(f"==========================================")
    print(f"Submitting inference request to {BASE_URL}/generate...")
    try:
        payload = {
            "prompt": "1girl, solo, holding a book, library background, looking at viewer",
            "model": model_name,
            "steps": 30,
            "cfg": 4.5,
            "width": 1024,
            "height": 1024
        }
        submit_resp = requests.post(f"{BASE_URL}/generate", json=payload, timeout=180)
        submit_resp.raise_for_status()
        job_id = submit_resp.json()["job_id"]
        print(f"Job submitted! ID: {job_id}. Polling for result...")

        start_time = time.time()
        while time.time() - start_time < 360: # 6 min timeout (larger to account for cold start + dynamic model swapping)
            result_resp = requests.get(f"{BASE_URL}/result/{job_id}", timeout=30)
            if result_resp.status_code == 200:
                if result_resp.headers.get("Content-Type") == "image/png":
                    with open(output_file, "wb") as f:
                        f.write(result_resp.content)
                    print(f"Success! Image saved to {output_file}")
                    return True
                else:
                    status_data = result_resp.json()
                    print(f"Status: {status_data['status']}...")
                    if status_data['status'] == 'failed':
                        print(f"Job failed: {status_data.get('error')}")
                        return False
            else:
                print(f"Status code: {result_resp.status_code}")
            
            time.sleep(5)
        
        print("Polling timed out.")
        return False
    except Exception as e:
        print(f"Error during inference: {e}")
        return False

def test_inference():
    # Test all three models
    success = True
    success &= run_test("anima", "test_output_anima.png")
    success &= run_test("kiwimix", "test_output_kiwimix.png")
    success &= run_test("hassaku", "test_output_hassaku.png")
    if success:
        print("\nAll models tested successfully!")
    else:
        print("\nSome tests failed.")

if __name__ == "__main__":
    test_inference()
