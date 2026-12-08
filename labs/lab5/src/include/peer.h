#pragma once

#include "pennyResult.h"
#include "conn.h"
#include "device.h"
#include <cstdlib>

struct PennyChannelPeer {
    PennyConn send;
    PennyConn recv;
};
