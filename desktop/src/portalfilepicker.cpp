// xdg-desktop-portal FileChooser over D-Bus (pattern from Omacut, MIT).
#include "portalfilepicker.h"

#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusReply>
#include <QUrl>
#include <QUuid>

PortalFilePicker::PortalFilePicker(QObject *parent) : FilePicker(parent) {}

void PortalFilePicker::savePng(const QString &title, const QString &suggestedName) {
    auto bus = QDBusConnection::sessionBus();
    QDBusInterface iface("org.freedesktop.portal.Desktop",
                         "/org/freedesktop/portal/desktop",
                         "org.freedesktop.portal.FileChooser", bus);
    if (!iface.isValid()) {
        emit failed(tr("xdg-desktop-portal FileChooser is unavailable."));
        return;
    }

    const QString token = "qwedit_" + QUuid::createUuid().toString(QUuid::Id128).left(12);
    QVariantMap opts;
    opts.insert("handle_token", token);
    opts.insert("current_name", suggestedName);

    QDBusReply<QDBusObjectPath> reply = iface.call("SaveFile", QString(), title, opts);
    if (!reply.isValid()) {
        emit failed(reply.error().message());
        return;
    }

    m_activeHandle = reply.value().path();
    bus.connect("org.freedesktop.portal.Desktop", m_activeHandle,
                "org.freedesktop.portal.Request", "Response",
                this, SLOT(onPortalResponse(uint, QVariantMap)));
}

void PortalFilePicker::onPortalResponse(uint response, const QVariantMap &results) {
    QDBusConnection::sessionBus().disconnect(
        "org.freedesktop.portal.Desktop", m_activeHandle,
        "org.freedesktop.portal.Request", "Response",
        this, SLOT(onPortalResponse(uint, QVariantMap)));
    m_activeHandle.clear();

    if (response != 0)
        return;  // user cancelled
    const QStringList uris = results.value("uris").toStringList();
    if (uris.isEmpty())
        return;
    const QUrl url(uris.first());
    if (url.isLocalFile())
        emit saveSelected(url.toLocalFile());
}
