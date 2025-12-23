import asyncio
import socket
import time
import re
import csv
from datetime import datetime
from bleak import BleakScanner, BleakClient

# Settings
PHONE_IP = "192.168.0.55" 
WIFI_PORT = 8888
SERVICE_UUID = "0000aaaa-0000-1000-8000-00805f9b34fb"
CHAR_UUID    = "0000dddd-0000-1000-8000-00805f9b34fb"

SYSTEM_PROMPT = "You are a helpful assistant."
STOP_TOKENS = ["<END>", "<end_of_turn>"]

# Test Parameters
AUTO_ITERATIONS = 10    # Number of test iterations
AUTO_COOL_TIME = 1    # Cooldown time between tests (seconds)
TEST_PROMPT = "What is love?"

# Functions
def parse_stats(raw_text):
    # regex: [STATS:temp:bat:mem:watts:status:inf_time]
    match = re.search(r"\[STATS:([\d\.]+):(\d+):(\d+):([\d\.]+):(\w+):(\d+)\]", raw_text)
    if match:
        return {
            "temp": float(match.group(1)),
            "bat": int(match.group(2)),
            "mem": int(match.group(3)),
            "watts": float(match.group(4)),
            "status": match.group(5),
            "inf_time": int(match.group(6))
        }
    return {"temp": 0.0, "bat": 0, "mem": 0, "watts": 0.0, "status": "N/A", "inf_time": 0}

def show_final_line(ttft, e2e, chars, stats, clean_res, iteration=None, print_header=True):
    gen_time = (e2e - ttft) / 1000
    tps = round(chars / gen_time, 2) if gen_time > 0 and chars > 0 else 0
    tpot = round((e2e - ttft) / chars, 2) if chars > 0 else 0
    
    h_ttft, v_ttft = "TTFT", f"{ttft:.0f}ms"
    h_e2e, v_e2e = "E2E", f"{e2e:.0f}ms"
    h_tpot, v_tpot = "TPOT", f"{tpot:.1f}"
    h_tps, v_tps = "TPS", f"{tps:.1f}"
    h_watts, v_watts = "Watts", f"{stats['watts']:.1f}W"
    h_temp, v_temp = "Temp", f"{stats['temp']:.1f}"
    h_mem, v_mem = "Mem", f"{stats['mem']}"
    h_bat, v_bat = "Bat", f"{stats['bat']}%"
    h_stat, v_stat = "Stat", f"{stats['status']}"

    if iteration is not None:
        h_prefix, v_prefix = f"{'Iter':<4} | ", f"{iteration:<4} | "
    else:
        h_prefix, v_prefix = "", ""

    header = h_prefix + f"{h_ttft:<10} | {h_e2e:<10} | {h_tpot:<6} | {h_tps:<6} | {h_watts:<7} | {h_temp:<6} | {h_mem:<8} | {h_bat:<5} | {h_stat:<8}"
    data = v_prefix + f"{v_ttft:<10} | {v_e2e:<10} | {v_tpot:<6} | {v_tps:<6} | {v_watts:<7} | {v_temp:<6} | {v_mem:<8} | {v_bat:<5} | {v_stat:<8}"

    if print_header:
        print(f"\n{header}")
        print("-" * len(header))
    
    print(data)
    if iteration is None: print() # Add newline for manual chat
    
    # Data for CSV
    return {
        "Iteration": iteration if iteration else 1,
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Inf_Time": stats['inf_time'],
        "TTFT": round(ttft, 0),
        "E2E": round(e2e, 0),
        "TPOT": tpot,
        "TPS": tps,
        "Watts": stats['watts'],
        "Temp": stats['temp'],
        "Mem": stats['mem'],
        "Bat": stats['bat'],
        "Status": stats['status'],
        "Response": clean_res.replace("\n", " ")
    }

def save_to_csv(mode_name, results):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cool_val = int(AUTO_COOL_TIME)
    filename = f"test_{timestamp}_{mode_name}_N{AUTO_ITERATIONS}_C{cool_val}.csv"
    
    if not results: return
    
    keys = results[0].keys()
    with open(filename, 'w', newline='', encoding='utf-8-sig') as f: # Excel Korean encoding fix utf-8-sig
        dict_writer = csv.DictWriter(f, fieldnames=keys)
        dict_writer.writeheader()
        dict_writer.writerows(results)
    print(f"\nCSV saved: {filename}")

# Wi-Fi
async def run_wifi_iteration(user_input, iteration_idx=None, silent=False, skip_header=False):
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(30.0)
        s.connect((PHONE_IP, WIFI_PORT))
        s.sendall(prompt.encode())

        full_raw, ttft, start_time = "", 0, time.time()
        last_time = start_time
        
        if not silent:
            print(f"\n{'Time Stamp':<12} | {'Inf. Time':>10} | Token")
            print("-" * 40)

        while True:
            chunk = s.recv(4096)
            if not chunk: break
            now = time.time()
            text = chunk.decode('utf-8', errors='ignore')
            full_raw += text
            
            delta = (now - last_time) * 1000
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            
            if ttft == 0 and len(text.strip()) > 0:
                ttft = (now - start_time) * 1000
            if not silent:
                print(f"{ts} | {delta:>8.1f}ms | {text}")
            last_time = now
            if any(token in full_raw for token in STOP_TOKENS): break

        e2e = (time.time() - start_time) * 1000
        stats = parse_stats(full_raw)
        clean_res = re.sub(r"\[STATS:.*?\]", "", full_raw).replace("<END>", "").strip()
        
        res_data = show_final_line(ttft, e2e, len(clean_res), stats, clean_res, iteration_idx, print_header=(not skip_header))
        s.close()
        return res_data
    except Exception as e:
        print(f"Wi-Fi Error: {e}")
        return None

# BLE
async def run_ble_iteration(client, user_input, iteration_idx=None, silent=False, skip_header=False):
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
    ctx = {"raw": "", "start": 0, "last": 0, "ttft": 0}
    end_event = asyncio.Event()

    def callback(sender, data):
        now = time.time()
        text = data.decode('utf-8', errors='ignore')
        
        if not ctx["raw"] and not silent:
            print(f"\n{'Time Stamp':<12} | {'Inf. Time':>10} | Token")
            print("-" * 40)

        ctx["raw"] += text
        
        delta = (now - ctx["last"]) * 1000 if ctx["last"] > 0 else 0
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        
        if ctx["ttft"] == 0 and len(text.strip()) > 0:
            ctx["ttft"] = (now - ctx["start"]) * 1000
        if not silent:
            print(f"{ts} | {delta:>8.1f}ms | {text}")
        ctx["last"] = now
        if any(token in ctx["raw"] for token in STOP_TOKENS): end_event.set()

    await client.start_notify(CHAR_UUID, callback)
    ctx["start"] = time.time()
    ctx["last"] = ctx["start"]
    await client.write_gatt_char(CHAR_UUID, prompt.encode())
    
    try:
        await asyncio.wait_for(end_event.wait(), timeout=60.0)
        stats = parse_stats(ctx["raw"])
        clean_res = re.sub(r"\[STATS:.*?\]", "", ctx["raw"]).replace("<END>", "").strip()
        res_data = show_final_line(ctx["ttft"], (time.time() - ctx["start"]) * 1000, len(clean_res), stats, clean_res, iteration_idx, print_header=(not skip_header))
        return res_data
    except Exception as e:
        print(f"BLE Error: {e}")
        return None
    finally:
        await client.stop_notify(CHAR_UUID)

# Auto Test Runner
async def auto_test(mode):
    mode_name = "wifi" if mode == '1' else "ble"
    print(f"\n[Test Mode] {mode_name.upper()}, N={AUTO_ITERATIONS}, CoolDown={AUTO_COOL_TIME}s")
    
    test_results = []
    
    if mode == '1':
        for i in range(1, AUTO_ITERATIONS + 1):
            res = await run_wifi_iteration(TEST_PROMPT, i, silent=True, skip_header=(i > 1))
            if res: test_results.append(res)
            if i < AUTO_ITERATIONS:
                await asyncio.sleep(AUTO_COOL_TIME)
    elif mode == '2':
        device = await BleakScanner.find_device_by_filter(lambda d, ad: SERVICE_UUID.lower() in ad.service_uuids)
        if not device: 
            print("Device not found."); return
        async with BleakClient(device) as client:
            for i in range(1, AUTO_ITERATIONS + 1):
                res = await run_ble_iteration(client, TEST_PROMPT, i, silent=True, skip_header=(i > 1))
                if res: test_results.append(res)
                if i < AUTO_ITERATIONS:
                    await asyncio.sleep(AUTO_COOL_TIME)
    
    if test_results:
        save_to_csv(mode_name, test_results)
    print("\nTest Completed")

# Main Menu
async def main():
    while True:
        print(f"\n--- EdgeLLM Tester (N={AUTO_ITERATIONS}, Cool={AUTO_COOL_TIME}s) ---")
        print("1. Chat (Wi-Fi)")
        print("2. Chat (BLE)")
        print("3. Test (Wi-Fi)")
        print("4. Test (BLE)")
        print("q. Quit")
        choice = input("Choice: ").strip().lower()

        if choice == '1':
            while True:
                user_input = input("\nUser (q to menu): ").strip()
                if user_input.lower() == 'q': break
                await run_wifi_iteration(user_input, silent=False)
        elif choice == '2':
            print("Scanning...")
            device = await BleakScanner.find_device_by_filter(lambda d, ad: SERVICE_UUID.lower() in ad.service_uuids)
            if device:
                async with BleakClient(device) as client:
                    while True:
                        user_input = input("\nUser (q to menu): ").strip()
                        if user_input.lower() == 'q': break
                        await run_ble_iteration(client, user_input, silent=False)
            else: print("Device not found.")
        elif choice == '3':
            await auto_test('1')
        elif choice == '4':
            await auto_test('2')
        elif choice == 'q':
            break

if __name__ == "__main__":
    try: asyncio.run(main())
    except KeyboardInterrupt: pass