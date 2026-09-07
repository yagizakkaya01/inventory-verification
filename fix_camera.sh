#!/bin/bash

echo "=== 1. OAK-D Kamera USB İzinleri (udev rules) Tanımlanıyor ==="
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules
sudo udevadm trigger

echo ""
echo "=== 2. USB Cihazları Listeleniyor ==="
lsusb

echo ""
echo "=== 3. DepthAI Kamera Taraması Yapılıyor ==="
python3 -c "
import depthai as dai
devs = dai.Device.getAllAvailableDevices()
if devs:
    print('>>> TEBRIKLER: Kamera basariyla bulundu! <<<')
    for d in devs:
        print('  - Cihaz ID:', d.getMxId(), '| Durum:', d.state)
else:
    print('>>> DIKKAT: Kamera sistem tarafindan gorunmuyor! <<<')
    print('Lutfen:')
    print('  1. Kameranin USB 3.0 (mavi) porta takili oldugundan emin olun.')
    print('  2. Kabloyu cikarip tekrar takin.')
"
