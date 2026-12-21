QT += core gui qml quick quickcontrols2 network dbus

CONFIG += c++17 release
DEFINES += DIRECT_XENOBRANE_SOURCE
TARGET = qwedit
TEMPLATE = app

INCLUDEPATH += $$PWD/src

HEADERS += \
    $$PWD/src/backend.h \
    $$PWD/src/filepicker.h \
    $$PWD/src/portalfilepicker.h \
    $$PWD/src/theme.h \
    $$PWD/src/translator.h \
    $$PWD/src/xenobrane_flight.h

SOURCES += \
    $$PWD/src/main.cpp \
    $$PWD/src/backend.cpp \
    $$PWD/src/portalfilepicker.cpp \
    $$PWD/src/theme.cpp \
    $$PWD/src/translator.cpp \
    $$PWD/src/xenobrane_flight.cpp

RESOURCES += $$PWD/src/resources.qrc
