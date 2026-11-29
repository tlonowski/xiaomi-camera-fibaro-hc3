-- Fibaro HC3 Lua Scene
-- Trigger: device 1412 (Xiaomi Person Sensor), property "value", operator "anyValue"

local lightId = 475   -- Replace with your dimmer/switch ID
local sensorId = 1412 -- Replace with your Person QuickApp ID
local isBreached = hub.getValue(sensorId, "value")

if isBreached then
    local hour = tonumber(os.date("%H"))
    local level = (hour >= 23 or hour < 6) and 25 or 99
    hub.call(lightId, "setValue", level)
else
    hub.sleep(10000)
    local nowVal, modTime = hub.getValue(sensorId, "value")
    if (not nowVal) and (os.time() - (modTime or 0) >= 9) then
        hub.call(lightId, "turnOff")
    end
end
