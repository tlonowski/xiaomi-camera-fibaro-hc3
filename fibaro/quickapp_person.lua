-- Fibaro HC3 QuickApp (type: com.fibaro.motionSensor)
-- QuickApp variable: autoResetSec = 50
-- Optional global variable in HC3: XiaomiHallPersons

function QuickApp:onInit()
    self:debug("Xiaomi Motion Sensor - init")
    self.resetTimer = nil
    self:updateProperty("value", false)
    self:updateProperty("log", "Persons: 0")
    fibaro.setGlobalVariable("XiaomiHallPersons", "0")
end

function QuickApp:triggerMotion(count)
    local n = tonumber(count) or 1
    local sec = tonumber(self:getVariable("autoResetSec")) or 50
    fibaro.setGlobalVariable("XiaomiHallPersons", tostring(n))
    self:updateProperty("log", "Persons: " .. n)
    self:updateProperty("value", true)
    self:debug("Persons detected: " .. n .. " (auto-reset in " .. sec .. "s)")
    if self.resetTimer then
        clearTimeout(self.resetTimer)
    end
    self.resetTimer = setTimeout(function()
        fibaro.setGlobalVariable("XiaomiHallPersons", "0")
        self:updateProperty("log", "Persons: 0")
        self:updateProperty("value", false)
        self.resetTimer = nil
    end, sec * 1000)
end

function QuickApp:clearMotion()
    if self.resetTimer then
        clearTimeout(self.resetTimer)
        self.resetTimer = nil
    end
    fibaro.setGlobalVariable("XiaomiHallPersons", "0")
    self:updateProperty("log", "Persons: 0")
    self:updateProperty("value", false)
    self:debug("Motion cleared on exit")
end
