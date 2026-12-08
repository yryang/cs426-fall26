#pragma once

#include "pennyResult.h"
#include "comm.h"

// Start the proxy thread that handles net transfers
PennyResult pennyProxyStart(PennyComm* comm);

// Shut down the proxy thread and wait for it to finish
PennyResult pennyProxyStop(PennyComm* comm);
