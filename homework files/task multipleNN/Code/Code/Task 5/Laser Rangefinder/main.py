# -*- coding: utf-8 -*-


import serial
import re
import math
import time
import numpy
import pandas as pd
import csv
import io

class UrgDevice(serial.Serial):
    def __init__(self):
        super(serial.Serial, self).__init__()

    def __del__(self):
        self.laser_off()

    def connect(self, port='/dev/ttyACM0', baudrate=9600, timeout=0.1):
        '''
        Connect to URG device
        port      : Port or device name. ex:/dev/ttyACM0, COM1, etc...
        baudrate  : Set baudrate. ex: 9600, 38400, etc...
        timeout   : Set timeout[sec]
        '''
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        try:
            self.open()
        except:
            return False

        if not self.isOpen():
            return False

        self.set_scip2()
        self.get_parameter()
        return True

    def is_open(self):
        '''If port is opening, return True.'''
        # aa = self.isOpen()

        return self.isOpen()

    def flush_input_buf(self):
        '''Clear input buffer.'''
        self.flushInput()

    def send_command(self, cmd):
        '''Send command to device.'''
        # REVISED ,COMPATIABLE PYTHON3
        self.write(cmd.encode())

    def __receive_data(self):
        # return self.readlines()
        #########################################
        # REVISED COMPATIBALE WITH PYTHON3
        aaa = self.readlines()

        # print('type of aaa： ', type(aaa))
        for i in range(len(aaa)):
            aaa[i] = bytes.decode(aaa[i])
        # print(' __receive_data, aaa = ',aaa)

        return aaa
        #############################################

    def set_scip2(self):
        '''Set SCIP2.0 protcol'''
        self.flush_input_buf()
        self.send_command('SCIP2.0\n')
        return self.__receive_data()

    def get_version(self):
        '''Get version information.'''
        if not self.isOpen():
            return False

        self.flush_input_buf()
        self.send_command('VV\n')
        get = self.__receive_data()
        return get

    def get_parameter(self):
        '''Get device parameter'''

        # if not self.is_open():
        # revised: 'bool' object is not callable, there is not BOOL!

        if not self.isOpen():
            return False

        self.send_command('PP\n')

        get = self.__receive_data()

        print('get_parameter, get :', get)

        # check expected value
        if not (get[:2] == ['PP\n', '00P\n']):
            return False

        # pick received data out of parameters
        self.pp_params = {}
        for item in get[2:10]:
            tmp = re.split(r':|;', item)[:2]
            self.pp_params[tmp[0]] = tmp[1]
        return self.pp_params

    def laser_on(self):
        '''Turn on the laser.'''
        # print('laser_on, isOpen :', self.isOpen())
        if not self.isOpen():
            return False

        self.send_command('BM\n')

        get = self.__receive_data()
        # print('laser_on, get : ', get)

        if not (get == ['BM\n', '00P\n', '\n']) and not (get == ['BM\n', '02R\n', '\n']):
            return False
        return True

    def laser_off(self):
        '''Turn off the laser.'''
        print('laser_off : turn off the laser')

        if not self.isOpen():
            return False

        self.flush_input_buf()
        self.send_command('QT\n')
        get = self.__receive_data()

        if not (get == ['QT\n', '00P\n', '\n']):
            return False
        return True

    def __decode(self, encode_str):
        '''Return a numeric which converted encoded string from numeric'''
        decode = 0

        for c in encode_str:
            decode <<= 6
            decode &= ~0x3f
            decode |= ord(c) - 0x30

        return decode

    def __decode_length(self, encode_str, byte):
        '''Return leght data as list'''
        data = []

        for i in range(0, len(encode_str), byte):
            split_str = encode_str[i: i + byte]
            data.append(self.__decode(split_str))

        return data

    def index2rad(self, index):
        '''Convert index to radian and reurun.'''
        rad = (2.0 * math.pi) * (index - int(self.pp_params['AFRT'])) / int(self.pp_params['ARES'])
        return rad

    def create_capture_command(self):
        '''create capture command.'''
        cmd = 'GD' + self.pp_params['AMIN'].zfill(4) + self.pp_params['AMAX'].zfill(4) + '01\n'
        return cmd

    def create_scan_command(self, byte=3, interval=0, num_scan=1):
        '''create scan command.'''
        if byte == 3:
            command = "MD"
        elif byte == 2:
            command = "MS"
        else:
            print("byte: 2 or 3")
            raise ValueError

        if interval > 9:
            print("interval should be 0~9")
            raise ValueError
        str_interval = str(interval)

        if num_scan < 100:
            str_num_scan = str(num_scan).zfill(2)
        else:
            str_num_scans = "00"

        cmd = command + self.pp_params['AMIN'].zfill(4) + self.pp_params['AMAX'].zfill(4) + '01' + str_interval \
              + str_num_scan + '\n'
        return cmd

    def scan_sec(self):
        '''Return time of a cycle.'''
        rpm = float(self.pp_params['SCAN'])
        return (60.0 / rpm)

    # 连续获取多圈数据 unfinished
    def scan(self, byte=3, interval=0, num_scan=1):
        cmd = self.create_scan_command()
        self.flush_input_buf()

        self.send_command(cmd)
        get = self.__receive_data()

        # if get[1] != "00P\n":
        #    print("Status: ", get[1][:-2])
        #    raise EnvironmentError

        if not (get[:2] == [cmd, '00P\n']):
            return [], -1

        for n in range(num_scan):
            pass
        data_list = data
        file = open('123.txt', 'w')
        file.write(str(data_list));
        file.close

    ## 获取一圈数据
    def capture(self):
        if not self.laser_on():
            print('laser off')
            return [], -1

        # Receive lenght data
        cmd = self.create_capture_command()
        self.flush_input_buf()

        # print('capture, cmd: ', cmd)
        self.send_command(cmd)
        time.sleep(0.1)

        get = self.__receive_data()

        # print('capture, get: ', get)

        # checking the answer
        if not (get[:2] == [cmd, '00P\n']):
            return [], -1

        # decode the timestamp
        tm_str = get[2][:-1]  # timestamp
        timestamp = self.__decode(tm_str)

        # decode length data
        length_byte = 0
        line_decode_str = ''
        if cmd[:2] == ('GS' or 'MS'):
            length_byte = 2
        elif cmd[:2] == ('GD' or 'MD'):
            length_byte = 3
        # Combine different lines which mean length data
        NUM_OF_CHECKSUM = -2
        for line in get[3:]:
            line_decode_str += line[:NUM_OF_CHECKSUM]

        # Set dummy data by begin index.
        self.length_data = [-1 for i in range(int(self.pp_params['AMIN']))]
        self.length_data += self.__decode_length(line_decode_str, length_byte)
        return (self.length_data, timestamp)


def main():
    data_list = []
    urg = UrgDevice()
    if not urg.connect('COM5'):
        print('Connect error')
        exit()
    else:
        print(urg)

    for i in range(10):
        data, tm = urg.capture()
        if data == 0:
            continue
        print(len(data), data)
        data_list.append(data)

    #name = ['one', 'two', 'three']
    #name2 = ['a', 'b', 'c']
    file_path = "C:/Users/User/PycharmProjects/james0218/"
    file_name = '223456.csv'
    f= io.open(file_path+file_name,'w',encoding='utf-8')
    test = pd.DataFrame(data=data_list)
    test.to_csv(file_name, encoding='gbk')


if __name__ == '__main__':
    main()
