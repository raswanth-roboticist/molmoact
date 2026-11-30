#!/usr/bin/env python3
"""
HITBOT eHand-6 CAN FD Driver for MolmoAct 2 Action Reasoning Suite
Supports Mode 0x04 (Zero Calibration), Mode 0x03 (5-Finger Stall Clamping), and Mode 0x02 (Open).
"""

import os
import time
import struct
import libusb_package
import usb.backend.libusb1
import usb.core
import usb.util

HAND_ID = 0x12


def _get_libusb_backend():
    candidates = [
        str(libusb_package.get_library_path() or ""),
        r"C:\Users\OMEN\Desktop\.venv\lib\site-packages\libusb_package\libusb-1.0.dll",
        r"C:\Users\OMEN\AppData\Local\Python\pythoncore-3.14-64\libusb-1.0.dll",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            b = usb.backend.libusb1.get_backend(find_library=lambda x, p=path: p)
            if b is not None:
                return b
    return usb.backend.libusb1.get_backend()


class CandlelightFD:
    def __init__(self):
        self.backend = _get_libusb_backend()
        self._find_device()

    def _find_device(self):
        self.dev = usb.core.find(idVendor=0x1d50, idProduct=0x606f, backend=self.backend)
        if not self.dev:
            raise RuntimeError("Candlelight CAN FD adapter not found on USB!")

    def init_can(self):
        for attempt in range(3):
            try:
                self.dev.ctrl_transfer(0x41, 2, 0, 0, struct.pack('<2I', 0, 0))
                break
            except Exception:
                time.sleep(0.3)
                try:
                    usb.util.dispose_resources(self.dev)
                except Exception:
                    pass
                self._find_device()
                if attempt == 2:
                    raise

        try:
            self.dev.set_configuration()
        except Exception:
            pass
        nom_bt = struct.pack('<5I', 0, 15, 4, 4, 8)
        self.dev.ctrl_transfer(0x41, 1, 0, 0, nom_bt)
        data_bt = struct.pack('<5I', 0, 5, 2, 2, 4)
        self.dev.ctrl_transfer(0x41, 10, 0, 0, data_bt)
        try:
            self.dev.ctrl_transfer(0x41, 12, 0, 0, struct.pack('<I', 1))
        except Exception:
            pass
        mode = struct.pack('<2I', 1, 0x0100 | 0x0010)
        self.dev.ctrl_transfer(0x41, 2, 0, 0, mode)

    def send_frame(self, can_id: int, payload: bytes):
        padded = payload + bytes(64 - len(payload))
        tx = struct.pack('<2I4B64sI', 0, can_id, 13, 0, 0x06, 0, padded, 0)
        self.dev.write(0x02, tx)

    def calibrate_hand(self):
        """Zeroes and calibrates all 6 motors (Mode 0x04) as specified in HITBOT eHand-6 manual p.9."""
        self.send_frame(HAND_ID, build_mode_frame(mode=0x04, speed=120, torque=200))
        time.sleep(1.5)
        self.send_frame(HAND_ID, build_mode_frame(mode=0x02, speed=180, torque=200, position=0))

    def grip_bottle(self, speed: int = 200, torque: int = 240):
        """Sends Mode 0x03 (Finger Close / Stall Clamping Mode, manual p.9 & p.21)."""
        self.send_frame(HAND_ID, build_mode_frame(mode=0x03, speed=speed, torque=torque, position=255))
        time.sleep(0.02)
        self.send_frame(HAND_ID, build_mode_frame(mode=0x03, speed=speed, torque=torque, position=255))

    def release_bottle(self, speed: int = 200, torque: int = 220):
        """Sends Mode 0x02 (Finger Open Mode, manual p.9 & p.21)."""
        self.send_frame(HAND_ID, build_mode_frame(mode=0x02, speed=speed, torque=torque, position=0))
        time.sleep(0.02)
        self.send_frame(HAND_ID, build_mode_frame(mode=0x02, speed=speed, torque=torque, position=0))

    def close(self):
        try:
            usb.util.dispose_resources(self.dev)
        except Exception:
            pass


def build_position_frame(positions: dict, speed: int = 160, torque: int = 220) -> bytes:
    data = bytearray(32)
    data[0] = 0xFD
    data[1] = 0x01
    for i in range(6):
        motor_id = i + 1
        pos = max(0, min(255, int(positions.get(motor_id, 0))))
        offset = 2 + i * 5
        data[offset]     = pos
        data[offset + 1] = speed
        data[offset + 2] = torque
        data[offset + 3] = 0x00
        data[offset + 4] = 0x00
    return bytes(data)


def build_mode_frame(mode: int, speed: int = 160, torque: int = 220, position: int = 0) -> bytes:
    data = bytearray(32)
    data[0] = 0xFD
    data[1] = mode
    for i in range(6):
        offset = 2 + i * 5
        data[offset]     = position
        data[offset + 1] = speed
        data[offset + 2] = torque
        data[offset + 3] = 0x00
        data[offset + 4] = 0x00
    return bytes(data)
