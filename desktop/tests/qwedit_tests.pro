QT += core gui quick quickcontrols2 network testlib dbus
CONFIG += c++17 testcase
DEFINES += DIRECT_XENOBRANE_SOURCE
TARGET = qwedit_tests
TEMPLATE = app

INCLUDEPATH += ../src

HEADERS += ../src/backend.h ../src/filepicker.h ../src/theme.h ../src/translator.h ../src/xenobrane_flight.h
SOURCES += qwedit_tests.cpp ../src/backend.cpp ../src/theme.cpp ../src/translator.cpp ../src/xenobrane_flight.cpp
