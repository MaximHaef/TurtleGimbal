#!/bin/bash
# Flash candleLight (gs_usb, socketcan) onto the CANable 2.0 and set up can0 at 1 Mbit/s.
#
# Before: hold the BOOT button (through the hole, with a toothpick) while plugging the adapter in.
# Run:    sudo bash ~/canable_fw/flash_candlelight.sh
# After:  unplug and plug the adapter in normally (no BOOT).
#
# Firmware: canable.io official build for the CANable 2.0, candleLight ba6b1dd
#   https://canable.io/builds/canable2/candlelight/canable2_fw-ba6b1dd.bin
# Back to slcan (old firmware, b158aa7), adapter in DFU mode:
#   sudo dfu-util -d 0483:df11 -c 1 -i 0 -a 0 -s 0x08000000:leave -D ~/canable_fw/canable2-b158aa7.bin
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

FW=canable2_fw-ba6b1dd.bin
FW_SHA256=81e6a6754a79843f6c8620c6a88b5646abf5c9723458e22b573fdab46d934bf8
RULE=/etc/udev/rules.d/80-canable-can0.rules

[ "$(id -u)" = 0 ] || { echo "ERROR: run with sudo"; exit 1; }
command -v dfu-util >/dev/null || { echo "ERROR: dfu-util missing: sudo apt install -y dfu-util can-utils"; exit 1; }

echo "== 1. firmware file"
echo "$FW_SHA256  $FW" | sha256sum -c -

echo "== 2. adapter in DFU mode?"
n=$(lsusb -d 0483:df11 | wc -l)
if [ "$n" != 1 ]; then
    echo "ERROR: expected exactly one STM32 DFU device (0483:df11), found $n."
    echo "       Unplug the adapter, hold BOOT, plug it in, release BOOT, run this again."
    exit 1
fi
lsusb -d 0483:df11

echo "== 3. backup of the current flash (read only; not critical if it fails)"
BACKUP=backup_before_$(date +%Y%m%d_%H%M%S).bin
dfu-util -d 0483:df11 -c 1 -i 0 -a 0 -s 0x08000000:32768 -U "$BACKUP" || echo "   backup failed, continuing"

echo "== 4. flash $FW"
dfu-util -d 0483:df11 -c 1 -i 0 -a 0 -s 0x08000000 -D "$FW"

echo "== 5. read back and compare"
SIZE=$(stat -c %s "$FW")
rm -f readback.bin
dfu-util -d 0483:df11 -c 1 -i 0 -a 0 -s 0x08000000:"$SIZE" -U readback.bin
if cmp "$FW" readback.bin; then
    echo "   VERIFY OK: flash matches $FW"
else
    echo "ERROR: flash does not match $FW. Do not unplug; run this script again."
    exit 1
fi

echo "== 6. udev rule: bring can0 up at 1 Mbit/s whenever the adapter is plugged in"
# Same bit timing as the old slcan firmware at 1 Mbit/s: 170 MHz / prescaler 10, 1+14+2 tq,
# SJW 1, sample point 88.2 %. tq 58 ns -> prescaler 10 on the 170 MHz CAN clock.
cat > "$RULE" <<'EOF'
# CANable 2.0 with candleLight firmware (gs_usb): can0 up at 1 Mbit/s, bit timing as the old slcan firmware
ACTION=="add", SUBSYSTEM=="net", KERNEL=="can*", ATTRS{idVendor}=="1d50", ATTRS{idProduct}=="606f", RUN+="/usr/sbin/ip link set %k up type can tq 58 prop-seg 7 phase-seg1 7 phase-seg2 2 sjw 1"
EOF
udevadm control --reload-rules
cat "$RULE"

echo
echo "DONE. Now unplug the adapter and plug it in again normally (no BOOT)."
