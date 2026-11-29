-- Fibaro HC3 Lua Scene
-- Triggers (operator "any"):
--   1) device 1412 (Person), property "value", operator "anyValue"
--   2) device 1413 (Dog), property "value", operator "anyValue"
--   3) global-variable "XiaomiHallPersons", operator "anyValue" (needed so 1 -> 2+ triggers immediately)

local primaryLightId = 416    -- Main corridor light (switch)
local secondaryLightId = 480  -- Extra dimmer turned on when >1 person is detected
local personId = 1412
local dogId = 1413

local pVal = hub.getValue(personId, "value")
local dVal = hub.getValue(dogId, "value")
local pCount = tonumber(hub.getGlobalVariable("XiaomiHallPersons")) or 0

if pVal or dVal then
    hub.call(primaryLightId, "turnOn")
    if pVal and pCount > 1 then
        local hour = tonumber(os.date("%H"))
        local level = (hour >= 23 or hour < 6) and 25 or 99
        hub.call(secondaryLightId, "setValue", level)
    end
else
    hub.sleep(10000)
    local pNow, pMod = hub.getValue(personId, "value")
    local dNow, dMod = hub.getValue(dogId, "value")
    local lastMod = math.max(pMod or 0, dMod or 0)
    if (not pNow) and (not dNow) and (os.time() - lastMod >= 9) then
        hub.call(primaryLightId, "turnOff")
        hub.call(secondaryLightId, "turnOff")
    end
end
